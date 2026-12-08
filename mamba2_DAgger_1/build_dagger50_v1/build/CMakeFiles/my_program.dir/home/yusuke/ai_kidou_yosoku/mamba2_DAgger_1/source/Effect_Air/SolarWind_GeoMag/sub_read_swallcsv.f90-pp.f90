# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/SolarWind_GeoMag/sub_read_swallcsv.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/SolarWind_GeoMag/sub_read_swallcsv.f90"
!> 20260410大きな改造点。
!> 計算開始の日付から72時間前、つまり3日前の日付から、
!> 計算終了の日付次の日のデータまでをとる。たとえば2025/11/02/13:00:00から2025/11/04/23:00:00まで
!> 計算するなら、2025/10/29から2025/11/05までのデータを切り取る。
!> これが、extract_sw.pyの改造点(今までは初期時刻の当日のデータしかとってなかった)。
!> 切り取ったsw_data.tmpを配列に入れる。データの種類としては、
!> その日の午前零時(UTC)をTCG(秒)に変換して計算開始時刻を原点にした値、の配列。
!> hairetsu_1day_sec_TCG。引数の0は計算開始日。上の例では、引数0の値は2025/11/02/00:00:00をTCGに変換し、
!> 開始時刻のTCGを引いた値を秒に直したものになる。
!> 一日をUTCで三時間ごとにとって、各々TCG(秒)に変換して開始時刻を原点にした値、の配列。
!> hairetsu_3h_sec_TCG。引数の0は計算開始時刻(の直前の3h値)。上の例では、引数0の値は2025/11/02/12:00:00をTCGに変換し、
!> 開始時刻のTCGを引いた値を秒に直したものになる。計算終了日の最後のデータまで確保しておく。
!> これは実用的な意図ではなくプログラムの書きやすさのためだけ。
!> F10.7など、一日に一回しか記録されないデータの配列。たとえばhairetsu_F107。
!> 0時の時間データhairetsu_1day_sec_TCGと同じ引数を持つ。
!> ap(2)など、3時間に一回記録されるデータの配列。例えばhairetsu_ap2。
!> 3hごとの時間データこhairetsu_3h_sec_TCGと同じ引数を持つ。
!> nrlmsis2.1,hwm14に渡すデータとして、
!> 前日のF10.7の値、当日中心の81日平均のF10.7の値、
!> 地磁気指数apの配列。ap(2)はその時刻での値(3時間値)で、
!> hwmにはこれだけが必要。
module mod_read_swallcsv
    use msis_constants, only : rp!kind=rpのため。
    use teisuu_EG, only : hairetsu_1day_sec_TCG,hairetsu_3h_sec_TCG, &
    &hairetsu_F107_81avg, hairetsu_F107_obs, hairetsu_ap_avg,hairetsu_ap_3h,&
    &utc_start,utc_end,tcg1_day_start, tcg2_day_start, &
    &idx_1d_min,idx_1d_max,idx_3h_min,idx_3h_max,&
    &hairetsu_kp_3h,hairetsu_kp_avg

    !20261010修正。
    use teisuu_EG, only : hairetsu_F107_obs_last81avg

    use mod_sub_utc_to_tcg

    implicit none

contains
    
!> 初期時刻、終了時刻から、必要なF10.7,apの値を配列に入れる。
!> 20260410 厳格版: 3時間ごとの時刻もすべてUTCからTCGへ個別に変換する。
!> テスト用として、読み込んだ全配列のデータを標準出力に書き出す。
subroutine read_swallcsv()
    implicit none

    integer :: stat, iunit, iostat, int_i, int_j
    integer :: num_days
    character(len=256) :: cmd
    character(len=10) :: date_str_tmp
    
    !read(iunit, *)で読み込むときの、1日分のデータの一時保持用。kpの分を追加した。ap_aのaは平均、kp_sのsは総和。
    real(8) :: f107a, f107o, ap_a, kp_s, f107last!最後のは20261010の修正で追加。
    real(8) :: ap_3h(1:8)
    real(8) :: kp_3h(1:8)
    


    ! TCG計算用
    real(8) :: tcg1, tcg2
    !UTCの時刻情報はYYYY-MM-DDTHH:MM:SS:NNNNNNNNNこの形に。
    character(len=128) :: utc_3h_str ! メモリ保護のため長めに確保し、後続の変数への干渉を防ぐ
    character(len=2)  :: hh_str

    ! 1. Python呼び出し
    ! py側で「開始3日前〜終了翌日」を抽出するように修正済み。
    write(cmd, '(A, A, A, A, A)') "python extract_sw.py ", utc_start(1:10), " ", utc_end(1:10)
    call execute_command_line(trim(cmd), wait=.true., exitstat=stat)
    if (stat /= 0) error stop "Error: Python script failed."

    ! 2. ファイルオープンと配列確保
    open(newunit=iunit, file='sw_data.tmp', status='old', action='read', iostat=iostat)
    if (iostat /= 0) error stop "Error: sw_data.tmp not found."

    !これは、切り取ったsw_data.tmpにある行の数。もし計算が
    !UTCでその日のうちに終るなら5、3日かかるなら7。
    read(iunit, *) num_days!これが5を下回ることはない。
    !write(*,*) "num_days=", num_days
    
    ! --- 配列の再割り当て (モジュール変数) ---
    if (allocated(hairetsu_1day_sec_TCG)) deallocate(hairetsu_1day_sec_TCG)
    if (allocated(hairetsu_F107_81avg))       deallocate(hairetsu_F107_81avg)
    if (allocated(hairetsu_F107_obs))      deallocate(hairetsu_F107_obs)
    if (allocated(hairetsu_ap_avg))       deallocate(hairetsu_ap_avg)
    if (allocated(hairetsu_3h_sec_TCG))   deallocate(hairetsu_3h_sec_TCG)
    if (allocated(hairetsu_ap_3h))    deallocate(hairetsu_ap_3h)

    if (allocated(hairetsu_kp_avg))   deallocate(hairetsu_kp_avg) ! DTM2020用に追加。
    if (allocated(hairetsu_kp_3h))    deallocate(hairetsu_kp_3h)  ! DTM2020用に追加。

    if (allocated(hairetsu_F107_obs_last81avg))    deallocate(hairetsu_F107_obs_last81avg)  ! DTM2020用に追加。20261010。
   

    !一日ごとのデータ。引数0が、計算開始時刻にとっての今日。引数が1増えると一日過ぎる。
    ! Python側で翌日分(Index 1)まで出力されるため、上限は num_days-4 となる。
    ! 例: 5日間なら -3, -2, -1, 0, 1。
    allocate(hairetsu_1day_sec_TCG(-3:num_days-4))
    allocate(hairetsu_F107_81avg(-3:num_days-4))
    allocate(hairetsu_F107_obs(-3:num_days-4))
    allocate(hairetsu_ap_avg(-3:num_days-4))

    allocate(hairetsu_kp_avg(-3:num_days-4))

    !3時間ごとのデータ。引数0が、計算開始時刻の日の午前0時utc。引数が1増えると3時間増える。
    ! 補間計算時、計算終了時刻が21:00以降の場合に翌日00:00(Index 8以降)を参照するため、
    ! 翌日分のスロットまで確実に確保する。
    allocate(hairetsu_3h_sec_TCG( (-3)*8 : (num_days-4)*8 + 7 ))
    allocate(hairetsu_ap_3h(  (-3)*8 : (num_days-4)*8 + 7 ))

    allocate(hairetsu_kp_3h(  (-3)*8 : (num_days-4)*8 + 7 ))

    allocate(hairetsu_F107_obs_last81avg(-3:num_days-4))

    
    !配列の下限と上限の数値を格納しておく。
    !l(u)bound(hairetsu,n)はhairetsuのn番目の次元の引数の下限値(上限値)。
    idx_1d_min=lbound(hairetsu_1day_sec_TCG,1)
    idx_1d_max=ubound(hairetsu_1day_sec_TCG,1)
    idx_3h_min=lbound(hairetsu_3h_sec_TCG,1)
    idx_3h_max=ubound(hairetsu_3h_sec_TCG,1)

    ! 3. データ読み込みと時刻変換
    do int_i = -3, num_days-4
        !read(iunit, *) date_str_tmp, f107a, f107o, ap_a
        read(iunit, *) date_str_tmp, f107a, f107o, ap_a, kp_s, f107last
        hairetsu_F107_81avg(int_i) = f107a
        hairetsu_F107_obs(int_i) = f107o
        hairetsu_ap_avg(int_i)  = ap_a
        hairetsu_kp_avg(int_i)=kp_s/8.0d0!総和を8で割って平均値に。

        hairetsu_F107_obs_last81avg(int_i)=f107last

        ! 2行目読み込み (既存のAP)
        read(iunit, *) ap_3h(1:8)
        ! 3行目読み込み (新規追加のKP)
        read(iunit, *) kp_3h(1:8)

        do int_j = 0, 7
            write(hh_str, '(I2.2)') int_j * 3!三時間ごとの値を整数として格納。
            !YYYY-MM-DDTHH:MM:SS:NNNNNNNNNこの形に。utcでの0,3,6,9,12,15,18,21時をtcgに。
            ! リスト読み込み時の境界安全のため、末尾に空白を付加
            utc_3h_str = date_str_tmp // "T" // hh_str // ":00:00:000000000  "
            call henkan_utc_to_tcg(utc_3h_str, tcg1, tcg2)
            
            ! 開始日の00:00 UTCを基準(原点)とした相対秒(TCG)を計算して格納
            hairetsu_3h_sec_TCG(int_i*8 + int_j) = &
            &((tcg1-tcg1_day_start) + (tcg2-tcg2_day_start)) * 86400.0d0 
            hairetsu_ap_3h(int_i*8 + int_j)  = ap_3h(int_j+1)

            hairetsu_kp_3h(int_i*8 + int_j)  = kp_3h(int_j+1)!Kpを追加。

            ! 00:00 UTCの値をその日の代表値として1日配列に格納
            if (int_j == 0) hairetsu_1day_sec_TCG(int_i) = hairetsu_3h_sec_TCG(int_i*8 + int_j)
        end do
    end do
    close(iunit)

    ! ==========================================================
    ! 【テスト用：全データ標準出力書き出し】
    ! ==========================================================
    write(*,*) "===== TEST OUTPUT: Space Weather Data Arrays ====="
    write(*,*) "Calculation Range (UTC): ", trim(utc_start), " to ", trim(utc_end)
    write(*,*) "Data Span: From Index", idx_1d_min, " to", idx_1d_max, "(Includes Next Day for interpolation)"
    write(*,*) "---------------------------------------------------"
    write(*,*) "Index | Rel_Time(1day) | F107avg  | F107obs  | Ap_Avg"
    
    do int_i = idx_1d_min, idx_1d_max
        write(*, '(I5, 1P, E15.6, 3F11.2)') &
            int_i, hairetsu_1day_sec_TCG(int_i), hairetsu_F107_81avg(int_i), &
            hairetsu_F107_obs(int_i), hairetsu_ap_avg(int_i)
    end do

    write(*,*) "---------------------------------------------------"
    write(*,*) "Index | Rel_Time(3h)   | Ap_Value"
    
    do int_i = idx_3h_min, idx_3h_max
        write(*, '(I5, 1P, E15.6, F11.2)') &
            int_i, hairetsu_3h_sec_TCG(int_i), hairetsu_ap_3h(int_i)
    end do
    write(*,*) "================ END OF TEST OUTPUT ================"

end subroutine read_swallcsv

end module mod_read_swallcsv
