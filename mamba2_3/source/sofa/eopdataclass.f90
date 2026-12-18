!> このモジュールでは、地球の自転に関するxp,yp,dut1,LODのデータをファイルから取得し、
!> 現在時刻utcでの値を決定するための一連のクラス構造を定義している。
!> このプログラムはそのままでは並列化に使えない。多分。冒頭のsaveなど、
!> 問題はいくつかある。できる範囲で改良しておく。
!> xp,yp,dut1,LODのほかに、DeltaX,DeltaYも取得することにした。
!> 20261007修正。計算期間の前後に補間用の日付を加えた必要区間だけを読み込み・保存するように変更。
!> 必要なEOP項目の欠測、MJDの読み取り失敗、日付の不連続・範囲不足では停止するように変更。
!> 欠測、データの取得失敗時に0にして続けることをやめた。
!> DUT1の補間方法の理解はちゃんと復習すること。
module class_eop_manager
    implicit none
    !save ! モジュール内の変数の状態を保持（静的メモリ確保）

    ! --- STEP 1: クラス（派生型）の定義 ---
    ! これがデータの「設計図」になります。
    type :: EOP_DATA
        real(8) :: mjd  ! 修正ユリウス日
        real(8) :: xp_arcsec   ! 極運動 x [arcsec]
        real(8) :: yp_arcsec   ! 極運動 y [arcsec]
        real(8) :: dut1_sec ! UT1-UTC [sec]
        real(8) :: LOD_milsec !LOD[ミリsec]
        real(8) :: delta_XX_milarcsec !ΔX [ミリarcsec]!XXにしているのは打ち間違い阻止のため。
        real(8) :: delta_YY_milarcsec !ΔY [ミリarcsec]
    end type EOP_DATA

    ! --- STEP 2: インスタンス配列の宣言 ---
    ! この時点では「箱を入れる棚」を予約しただけで、中身（メモリ）は空です。
    !この配列は十分大きく確保しているが、実際のデータの数はtotal_rowsである。
    !このインスタンスとtotal_rowsは並列化の前に値を代入してしまうので、
    !並列化に影響しない。
    type(EOP_DATA), allocatable,save :: eop_table(:)
    integer,save :: total_rows = 0

contains

    ! --- STEP 3: インスタンスの生成とデータ流し込み ---
    !> このサブルーチンを実行するとき、eop_tableという名前のインスタンスが30000個できる。←20261007修正。作らない。 
    !> その理由は、計算する期間を先に決めてからこのサブルーチンを実行するようにしたので。
    !> 30000というのは、データファイルの量から見て今十分な値。 ←20261007修正。作らない。 
    !> フォーマットはhttps://maia.usno.navy.mil/ser7/readme.finals2000Aにある。
    !> 20261007修正。dut1の計算などのデータファイルが読み込めない場合をどうするかという例外処理が面倒だったので、
    !> データを読み込めない場合は0とおくのではなくエラーで止めるようにした。そのため、このサブルーチンの引数はデータのファイル名だけでなく、
    !> 計算期間の-1,+2も含むようにした。    
    !> subroutine load_eop_file(filename)
    subroutine load_eop_file(filename, required_mjd_first, required_mjd_last)
        character(len=*), intent(in) :: filename

    !20261007修正。必要区間の両端。いずれもUTC 0時の整数MJD。
    !required_mjd_first：計算開始日－1日
    !required_mjd_last ：計算終了日＋2日
    real(8), intent(in) :: required_mjd_first, required_mjd_last


        integer :: i, ios,ios1

        !20261007修正。データ配列の個数。
        integer :: required_rows
        !読み込んだ行が必要区間内か判断するための一時的なMJD。
        real(8) :: mjd_from_file



        character(len=200) :: line

        !↓20261007修正。計算期間に応じた配列の大きさにする。データの全コピーはしない。
        ! ! 【重要】ここで実際にメモリ上の「インスタンス」を3万個分生成します。
        ! ! allocate命令によって、メモリ上に連続した領域が確保されます。
        ! if (.not. allocated(eop_table)) allocate(eop_table(30000))
        ! !この30000というのは適当な数字。ファイルの行数より多いので問題ないという判断。
        !日付に基づく読み込みはこうする。ここの修正内容はAIの出力なので確認が必要。
        ! 引数はUTC 0時の整数MJDで、昇順であること。
if (required_mjd_first /= aint(required_mjd_first) .or. &
    required_mjd_last  /= aint(required_mjd_last) .or. &
    required_mjd_last < required_mjd_first) then
    error stop 'EOP: invalid required MJD range.'
end if

! 両端の日を含めた必要行数。
required_rows = int(required_mjd_last - required_mjd_first) + 1

! 開始日－1日～終了日＋2日なので、最低4行。
if (required_rows < 4) then
    error stop 'EOP: required date range must contain at least four days.'
end if

if (allocated(eop_table)) deallocate(eop_table)
allocate(eop_table(required_rows))
total_rows = 0
!↑20261007修正。


        !この指示はカレントディレクトリ、つまりexeがある場所。
        open(300, file=filename, status='old', action='read', iostat=ios)
        if (ios /= 0) then
            print *, "Fatal Error: EOP file not found: ", filename
            error stop
        end if

        i = 0
        do
            !↓20261007修正。ファイルの全部は読まない。
            ! read(300, '(A)', iostat=ios) line
            ! if (ios /= 0) exit !ファイルの終わりまで来たらループを抜けるようにしている。直前のread(300)の所で、
            ! !データがなければiosの値が0じゃなくなるようになっている。
            
            ! i = i + 1
            ! ! 各インスタンス（配列の各要素）のプロパティに値を代入していく
            ! ! これが「初期化」のプロセスになります。
            
            ! ! MJDの読み込み
            ! if (len(line) >= 15) then!15文字目まで存在すれば。
            ! read(line(8:15), *, iostat=ios1) eop_table(i)%mjd
            ! if (ios1 /= 0) eop_table(i)%mjd = 0.0d0!読み込みに失敗したら0にする。
            ! end if
            !次のように修正する。AI出力、未確認。
read(300, '(A)', iostat=ios) line

if (is_iostat_end(ios)) exit

if (ios /= 0) then
    error stop 'EOP: file read error.'
end if

! 保存する前に、まず日付だけ読む。
read(line(8:15), *, iostat=ios1) mjd_from_file

if (ios1 /= 0) then
    error stop 'EOP: cannot read MJD.'
end if

! 必要区間より前の日は、EOP各項目を読まずに次の行へ。
if (mjd_from_file < required_mjd_first) cycle

! 必要区間より後に到達したら、読み込み終了。
if (mjd_from_file > required_mjd_last) exit

! 保存すべき日付と一致するか確認する。
! 開始日の欠落、区間内の日付の欠落・重複・逆順を検出する。
if (mjd_from_file /= required_mjd_first + dble(i)) then
    write(*,*) 'EOP: unexpected MJD.'
    write(*,*) 'Expected: ', required_mjd_first + dble(i)
    write(*,*) 'Actual:   ', mjd_from_file
    error stop
end if

i = i + 1
eop_table(i)%mjd = mjd_from_file
            !↑20261007修正。



            ! DUT1の読み込み（確定値 155:164 を優先）
            !文字列が165以上の長さであれば。
            if (len(line) >= 165 .and. len_trim(adjustl(line(155:165))) > 0) then
                read(line(155:165), *,iostat=ios1) eop_table(i)%dut1_sec
                if (ios1 /= 0) error stop 'dut1 165' !eop_table(i)%dut1_sec=0.0d0
            else if(len(line) >= 68) then
                read(line(59:68), *,iostat=ios1) eop_table(i)%dut1_sec
                if (ios1 /= 0) error stop 'dut1 68' !eop_table(i)%dut1_sec=0.0d0
            end if

            ! xp,yp,LODも同様に...
            if (len(line) >= 144 .and. len_trim(adjustl(line(135:144))) > 0) then
                read(line(135:144), *,iostat=ios1) eop_table(i)%xp_arcsec
                if (ios1 /= 0) error stop 'xp 144' !eop_table(i)%xp_arcsec=0.0d0
            else if(len(line) >= 27) then
                read(line(19:27), *,iostat=ios1) eop_table(i)%xp_arcsec
                if (ios1 /= 0) error stop 'xp 27' !eop_table(i)%xp_arcsec=0.0d0
            end if

            if (len(line) >= 154 .and. len_trim(adjustl(line(145:154))) > 0) then
                read(line(145:154), *,iostat=ios1) eop_table(i)%yp_arcsec
                if (ios1 /= 0) error stop 'yp 154' !eop_table(i)%yp_arcsec=0.0d0
            else if(len(line) >= 46) then
                read(line(38:46), *,iostat=ios1) eop_table(i)%yp_arcsec
                if (ios1 /= 0) error stop 'yp 46' !eop_table(i)%yp_arcsec=0.0d0
            end if


            if (len(line) >= 86 .and. len_trim(adjustl(line(80:86))) > 0) then
                read(line(80:86), *,iostat=ios1) eop_table(i)%LOD_milsec
                if (ios1 /= 0)  error stop 'LOD 86' !eop_table(i)%LOD_milsec=0.0d0
            else
                 error stop 'LOD else' !eop_table(i)%LOD_milsec=0.0d0!空欄なら0にしておく。
            end if


            !Delta X,Delta Yも同様に。

            ! Bull. B (確定値 166:175, 176:185) を優先して読み込む

            if (len(line) >= 175 .and. len_trim(adjustl(line(166:175))) > 0) then
                read(line(166:175), *, iostat=ios1) eop_table(i)%delta_XX_milarcsec
                if (ios1 /= 0) error stop 'DeltaX 175' !eop_table(i)%delta_XX_milarcsec = 0.0d0
            else if (len(line) >= 106) then
                ! Bull. B がなければ Bull. A (98:106) から読み込む
                read(line(98:106), *, iostat=ios1) eop_table(i)%delta_XX_milarcsec
                if (ios1 /= 0) error stop 'DeltaXp 106' !eop_table(i)%delta_XX_milarcsec = 0.0d0
            else
                 error stop 'DeltaX else' !eop_table(i)%delta_XX_milarcsec = 0.0d0
            end if



            if (len(line) >= 185 .and. len_trim(adjustl(line(176:185))) > 0) then
                read(line(176:185), *, iostat=ios1) eop_table(i)%delta_YY_milarcsec
                if (ios1 /= 0)  error stop 'DeltaY 185' !eop_table(i)%delta_YY_milarcsec = 0.0d0
            else if (len(line) >= 125) then
                ! Bull. B がなければ Bull. A (117:125) から読み込む
                read(line(117:125), *, iostat=ios1) eop_table(i)%delta_YY_milarcsec
                if (ios1 /= 0) error stop 'DeltaY 125' !eop_table(i)%delta_YY_milarcsec = 0.0d0
            else
                 error stop 'DeltaY else' !eop_table(i)%delta_YY_milarcsec = 0.0d0
            end if


!20261007修正。必要区間の最終日を取得できたら、以降の行は読まない。
if (i == required_rows) exit           

        end do
        
        total_rows = i
        close(300)

!20061007修正。ファイルの先頭・末尾などで必要な日付が不足していないか確認。
if (total_rows /= required_rows) then
    write(*,*) 'EOP: required date range is not fully available.'
    write(*,*) 'Required MJD range: ', &
               required_mjd_first, required_mjd_last
    write(*,*) 'Required rows: ', required_rows, ' Loaded rows: ', total_rows
    error stop
end if


        print *, "Successfully loaded", total_rows, " EOP instances."
    end subroutine load_eop_file


    !> 今の瞬間をMJDに変換した値にとって、「今日」がデータの何行目かを計算する。
    !> idx行目にあるはず。eop_table()%mjdは1ずつ増えるから。
    !> データの欠落や重複が本当にないかを確認するプロセスを挟んでおいたほうが良い。
pure function get_index_from_mjd(target_mjd) result(idx)
    real(8), intent(in) :: target_mjd
    integer :: idx
    ! 最初の行のMJDを基準にして、差分からインデックスを計算
    idx = int(target_mjd - eop_table(1)%mjd) + 1
    
    ! 安全のためのガード（範囲外アクセス防止）
    if (idx < 2) idx = 2
    if (idx > total_rows - 2) idx = total_rows - 2
end function get_index_from_mjd

!> 補間のために、今のMJDの日utcと、その周辺の4日分のデータをとる。
!> 今日がcenter_idxで、k=0。昨日がk=-1、明日がk=1、明後日がk=2。
pure subroutine get_eop_window(target_mjd, now_xp,now_yp,now_dut1,now_LOD,&
                                &now_DeltaXX,now_DeltaYY)
    real(8), intent(in) :: target_mjd
    real(8), intent(out) :: now_xp,now_yp,now_dut1,now_LOD
    real(8), intent(out) :: now_DeltaXX,now_DeltaYY

    !補間に使う4日分。昨日-1、今日0、明日1、明後日2。
    real(8) :: mjds(-1:2), xps(-1:2), yps(-1:2), dut1s(-1:2),w(-1:2),LODs(-1:2),d
    real(8) :: DeltaXXs(-1:2),DeltaYYs(-1:2)
    integer :: center_idx, k

    center_idx = get_index_from_mjd(target_mjd)
    
    ! 計算に必要な前後4点（i-1, i, i+1, i+2）をコピー
    do k = -1, 2
        mjds(k)  = eop_table(center_idx + k)%mjd
        xps(k)   = eop_table(center_idx + k)%xp_arcsec
        yps(k)   = eop_table(center_idx + k)%yp_arcsec
        dut1s(k) = eop_table(center_idx + k)%dut1_sec
        LODs(k)=eop_table(center_idx + k)%LOD_milsec
        DeltaXXs(k)=eop_table(center_idx+k)%delta_XX_milarcsec
        DeltaYYs(k)=eop_table(center_idx+k)%delta_YY_milarcsec
    end do


!dut1の補間計算。まず、閏秒の処理。
! 1. 昨日(-1) と 今日(0) の間の段差チェック
! 昨日のDUT1が今日より約1秒小さい（＝昨日と今日の間に閏秒があった）
if ( (dut1s(0) - dut1s(-1)) > 0.5d0 ) then
        dut1s(-1) = dut1s(-1) + 1.0d0  ! 過去を今日の基準に持ち上げる
end if

! 2. 今日(0) と 明日(1) の間の段差チェック
! 明日のDUT1が今日より約1秒大きい（＝今日と明日の間に閏秒がある）
if ( (dut1s(1) - dut1s(0)) > 0.5d0 ) then
    dut1s(1:2) = dut1s(1:2) - 1.0d0 ! 明日と明後日を今日の基準に引き下げる
end if

! 3. 明日(1) と 明後日(2) の間の段差チェック
! 明後日のDUT1が明日より約1秒大きい
if ( (dut1s(2) - dut1s(1)) > 0.5d0 ) then
    dut1s(2) = dut1s(2) - 1.0d0    ! 明後日を今日の基準に引き下げる
end if
!閏秒の調整ここまで。

!補間は4点を通る三次方程式で。
! 3. 相対時刻 d の算出 (0 <= d < 1)
    ! 当日の0時(mjds(0))からの経過日数
    d = target_mjd - mjds(0)

    !(x_j,y_j)の4点を通る三次方程式を導き、独立変数をdにしたときの、各y_jにかかる係数。
    !三次方程式を書いて確認した。
    w(-1) = -d * (d - 1.0d0) * (d - 2.0d0) / 6.0d0
    w(0)  = (d + 1.0d0) * (d - 1.0d0) * (d - 2.0d0) / 2.0d0
    w(1)  = -(d + 1.0d0) * d * (d - 2.0d0) / 2.0d0
    w(2)  = (d + 1.0d0) * d * (d - 1.0d0) / 6.0d0

    !今の時刻utcでの補間値の算出
    now_xp   = dot_product(w, xps)
    now_yp   = dot_product(w, yps)
    now_dut1 = dot_product(w, dut1s)
    now_LOD=dot_product(w,LODs)
    now_DeltaXX=dot_product(w,DeltaXXs)
    now_DeltaYY=dot_product(w,DeltaYYs)

end subroutine get_eop_window


end module class_eop_manager