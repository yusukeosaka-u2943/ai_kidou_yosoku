!> このファイルはプログラムの本体を実行したときに海洋潮汐の
!> 係数データをfes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txtから
!> 読み取るサブルーチンと、それに関する諸々を記載するソースファイルである。
module mod_ocean_tide_class
    implicit none

    ! 個々の分潮データを保持するクラス。
    type :: keisuu_Class_bunchou
            character(len=:), allocatable :: name  ! 分潮名 (M2, Om2...)
            real(8) :: doodson                     ! Doodson番号
            real(8) :: hairetsu_n_doodson(1:6) !位相の計算に使う、分潮ごとの6成分の値。実数で格納しておく。
            ! この分潮に関してデータが与えてある(n,m)の数。
            ! 配列の大きさを決める値なので、安全策として初期値0を代入している。
            integer :: num_terms = 0               
            
            ! データを格納する配列
            !ファイルにそのデータがnum_terms行あれば、1:num_termsで配列化する。
            !k行目のn,mなどの値がint_n_Pnm(k),int_m_Pnm(k)などに格納される。
            integer, allocatable :: int_n_Pnm(:), int_m_Pnm(:)!k行目のデータが対応するCnm,Snmのn,mの値を格納。
            real(8), allocatable :: dc_plus(:), ds_plus(:)
            real(8), allocatable :: dc_minus(:), ds_minus(:)
!データの形式は↓。
!Coefficients to compute variations in normalized Stokes coefficients (unit = 10^-11)
!Ocean tide model: FES2014b up to (100,100)
!(+ equilibrium Om1/Om2, S1 atmospheric tide included, MSf is from FES2014c)
!Doodson Darw  l   m    DelC+     DelS+       DelC-     DelS-
!とfes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txtには記載されている。
!Darwというのは人名に由来しており、分潮の名前のラベル。


        contains
            ! この型のインスタンスに対して実行できる操作。
            procedure :: shoki_data_dainyuu
            procedure :: keisan_hoseichi_delta_CnmSnm
    end type keisuu_Class_bunchou


!> 複数の分潮をまとめて管理し、ファイルからの読み込みや
!> 全体の合算計算を担当するマネージャークラス。
!> 分潮ごとのデータをまとめたクラス、をまとめたクラス。
    type :: Bunchou_zentai_teigi
        ! 36個の分潮インスタンスを格納する動的配列。
        ! yomikomi_fes2014bの中で配列の大きさは決定される。
        type(keisuu_Class_bunchou), allocatable :: bunchou_class_hairetsu(:)
        
        ! このモデルに含まれる分潮の総数（通常は36）。
        integer :: kosuu_bunchou = 0
    contains
        ! ファイルを読み込み、内部のbunchou(:)を生成・初期化するメソッド。
        procedure :: yomikomi_fes2014b
        ! 全ての分潮の寄与を合計して、計算している瞬間の Delta Cnm / Snm を計算するメソッド。
        procedure :: keisan_CnmSnm_doutekihosei

    end type Bunchou_zentai_teigi


!このモジュールを読み込んだプログラム単位において、インスタンスbuncho_zentai_jittaiに
!値を与えたり、値を使うことができる。
type(Bunchou_zentai_teigi), save :: buncho_zentai_jittai
!例えばメインプログラムの最初に次をすることで、係数データの取得が完了する。ファイルパスは正しいものにする。
!call buncho_zentai_jittai%yomikomi_fes2014b("fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt")
!動的補正を考えるときは、それを考えるところでbeta6のベクトルを計算したうえで、
!call buncho_zentai_jittai%keisan_CnmSnm_doutekihosei(self, beta_6seibun, hosei_Cnm_kaiyou, hosei_Snm_kaiyou)
!とすれば、配列として海洋潮汐の補正分hosei_Cnm_kaiyou, hosei_Snm_kaiyouが得られる。
!係数がかかるルジャンドル関数の規格化はちゃんと確認する。

contains


!> ファイルを読み込み、bunchou(:) 配列を構築する（n >= 2 のみ抽出）。
!> Bunchou_zentai_teigiで使う手続き。
!> file_pathは拡張子を含むファイル名までを含むパス。
!> 一括メモリ読み込み＆1パス分類アルゴリューション（完全版）
subroutine yomikomi_fes2014b(self, file_path)
    class(Bunchou_zentai_teigi), intent(inout) :: self
    character(len=*), intent(in) :: file_path
    
    integer :: iunit, iostat_temp, int_k, int_i, int_w, w_idx
    character(len=256) :: line
    
    !一括してファイルデータを取得する30万行の巨大一時配列。
    !30万という数字はファイルの行が18万ちょっとなため。
    real(8), allocatable :: raw_doodson(:)
    character(len=4), allocatable :: raw_darw(:)
    integer, allocatable :: raw_n(:), raw_m(:)
    real(8), allocatable :: raw_dcp(:), raw_dsp(:), raw_dcm(:), raw_dsm(:)
    integer :: total_lines!データの行の総数。
    
    !分潮判定用のユニーク配列
    character(len=4), allocatable :: unique_names(:)
    real(8), allocatable :: unique_doodsons(:)
    logical :: is_new_wave!既存の名前ではないときにT。
    
    !分潮ごとの2次元配列。二個目の引数が各分潮。
    integer, allocatable :: sub_n_Pnm(:,:), sub_m_Pnm(:,:)
    real(8), allocatable :: sub_dcp(:,:), sub_dsp(:,:), sub_dcm(:,:), sub_dsm(:,:)
    integer, allocatable :: sub_count(:)!その分潮に関するデータ数。
    
    ! 各分潮への引き渡し用ジャストサイズ一時配列
    integer, allocatable :: final_n_Pnm(:), final_m_Pnm(:)
    real(8), allocatable :: final_dcp(:), final_dsp(:), final_dcm(:), final_dsm(:)

    !特定の分潮に対するデータの総数。
    integer :: n_size
    

    ! 巨大配列の動的確保
    allocate(raw_doodson(300000), raw_darw(300000))
    allocate(raw_n(300000), raw_m(300000))
    allocate(raw_dcp(300000), raw_dsp(300000), raw_dcm(300000), raw_dsm(300000))

    !newunitはintent(out)で、使ってない番号を自動で探してそれをiunitに代入する。
    !Fortran2008以降の機能。
    open(newunit=iunit, file=file_path, status='old', action='read', iostat=iostat_temp)
    if (iostat_temp /= 0) then!ファイルの読み込みができなかったら終える。
        write(*,*) "Error: Cannot open file: ", file_path
        error stop
    end if

    ! --- STEP 1: 全データを1回だけで一括格納 ---
    total_lines = 0
    do
        read(iunit, '(A)', iostat=iostat_temp) line
        if (iostat_temp < 0) exit !最後の行の次に来たら終える。

            ! ヘッダー行をスキップ
            !もしその行の最初の8文字が 0123456789.でなければ、もしくは行自体が短ければ、
            !それはヘッダーであって、データが書いてある行ではないとみなす。
            !verify(文字列,リスト)は、リストに含まれない文字が文字列の最初に現れる番目を返す関数。
            !もしそのような文字がなければ0を返す。今回は、0以外が返ってきたら
            !その行はデータがないと判断して処理。
            !cycleはこのdoループの今回の試行はここで切り上げて、次の値でdoループを回せという指示。
            !つまりデータ行じゃないと判断されたら、これ以降のデータ抽出は行わず、次の行を調べる。
            !doループの外には出ない(exitではない)。
        if (verify(line(1:8), ' 0123456789.') /= 0 .or. len_trim(line) < 20) cycle
        
        total_lines = total_lines + 1
        read(line, *) raw_doodson(total_lines), raw_darw(total_lines), &
                      raw_n(total_lines), raw_m(total_lines), &
                      raw_dcp(total_lines), raw_dsp(total_lines), &
                      raw_dcm(total_lines), raw_dsm(total_lines)
    end do
    close(iunit)

    !今の段階で、total_linesの値が、データの行数。

    ! --- STEP 2: 異なるdarwの文字列の個数を網羅的に調べる ---
    allocate(unique_names(total_lines), unique_doodsons(total_lines))!本当はこんなに大きい配列にしなくていいけど。
    self%kosuu_bunchou = 0
    
        do int_k = 1, total_lines!全ての行に対して名前を調べる。
            is_new_wave = .true.
            !最初の一行では、次のdoは実施されないので、kosuu_bunchouが1増える。
            do int_w = 1, self%kosuu_bunchou!既存の名前と比較する。
                if (raw_darw(int_k) == unique_names(int_w)) then
                    is_new_wave = .false.!同じ名前があれば抜ける。
                    exit
                end if
            end do
            
            if (is_new_wave) then
                self%kosuu_bunchou = self%kosuu_bunchou + 1
                unique_names(self%kosuu_bunchou) = raw_darw(int_k)
                unique_doodsons(self%kosuu_bunchou) = raw_doodson(int_k)
            end if
        end do
    
    !この時点で、分潮の総数self%kosuu_bunchouが求まった。

    !各分潮のデータを格納するインスタンスの配列をここで作る。
    allocate(self%bunchou_class_hairetsu(self%kosuu_bunchou))

    !(第二引数の)分潮ごとに6つの値を格納する配列を作る。第一引数はデータの数で、
    !せいぜい100^2なので、余裕を見て20000にしている。
    allocate(sub_n_Pnm(20000, self%kosuu_bunchou), sub_m_Pnm(20000, self%kosuu_bunchou))
    allocate(sub_dcp(20000, self%kosuu_bunchou), sub_dsp(20000, self%kosuu_bunchou))
    allocate(sub_dcm(20000, self%kosuu_bunchou), sub_dsm(20000, self%kosuu_bunchou))
    allocate(sub_count(self%kosuu_bunchou))!各分潮に対するデータ数。
    sub_count = 0 

    !生データを全部調べて、一つずつ分潮に分配していく。
    !分潮ごとにデータが整理されていなくても対応できるようになっている。
    !実際には分潮ごとにデータはまとめられているはずだけど。
    do int_k = 1, total_lines
        if (raw_n(int_k) < 2) cycle ! n >= 2 のときのみ抽出
        
        ! この行のデータがどの分潮インデックスに属するか検索
        do int_w = 1, self%kosuu_bunchou
            if (raw_darw(int_k) == unique_names(int_w)) then
                w_idx = int_w!w_idxは分潮の番号を表している。
                exit
            end if
        end do
        
        ! 対象の分潮の一時配列へ順番に格納
        sub_count(w_idx) = sub_count(w_idx) + 1
        sub_n_Pnm(sub_count(w_idx), w_idx)   = raw_n(int_k)
        sub_m_Pnm(sub_count(w_idx), w_idx)   = raw_m(int_k)
        sub_dcp(sub_count(w_idx), w_idx) = raw_dcp(int_k)
        sub_dsp(sub_count(w_idx), w_idx) = raw_dsp(int_k)
        sub_dcm(sub_count(w_idx), w_idx) = raw_dcm(int_k)
        sub_dsm(sub_count(w_idx), w_idx) = raw_dsm(int_k)

        !20000を超えることは絶対ないはずだけど、一応。
        if (sub_count(w_idx) > 20000) then
            write(*,*) "Error: Sub-array limit (20000) exceeded for wave: ", unique_names(w_idx)
            write(*,*) "sub_count(w_idx)=", sub_count(w_idx)
            error stop
        end if

    end do
    
    !この時点で、最初に格納した30万行の巨大生配列を完全に解除！
    deallocate(raw_doodson, raw_darw, raw_n, raw_m, raw_dcp, raw_dsp, raw_dcm, raw_dsm)

    ! --- STEP 4: 各分潮ごとにちょうどいいサイズに再調整して格納 ---
    do int_i = 1, self%kosuu_bunchou

        n_size = sub_count(int_i)
        
        ! ちょうどのサイズで一時配列をアロケート
        allocate(final_n_Pnm(n_size), final_m_Pnm(n_size))
        allocate(final_dcp(n_size), final_dsp(n_size), final_dcm(n_size), final_dsm(n_size))
        
        !ぴったりの大きさの配列へデータをコピーする。
        final_n_Pnm   = sub_n_Pnm(1:n_size, int_i)
        final_m_Pnm   = sub_m_Pnm(1:n_size, int_i)
        final_dcp = sub_dcp(1:n_size, int_i)
        final_dsp = sub_dsp(1:n_size, int_i)
        final_dcm = sub_dcm(1:n_size, int_i)
        final_dsm = sub_dsm(1:n_size, int_i)
        
        ! 各クラスインスタンスの初期化手続きを呼び出し、値を完全に引き渡す
        call self%bunchou_class_hairetsu(int_i)%shoki_data_dainyuu(&
            unique_names(int_i), unique_doodsons(int_i), &
            final_n_Pnm, final_m_Pnm, final_dcp, final_dsp, final_dcm, final_dsm)
            
        ! 次の分潮では新しく配列を定義するので解除しておく。
        deallocate(final_n_Pnm, final_m_Pnm, final_dcp, final_dsp, final_dcm, final_dsm)
    end do

    ! 不要になったすべての一時配列を完全に解除して終了。
    deallocate(unique_names, unique_doodsons)
    deallocate(sub_n_Pnm, sub_m_Pnm, sub_dcp, sub_dsp, sub_dcm, sub_dsm, sub_count)

end subroutine yomikomi_fes2014b


!> 各分潮インスタンスに読み込みデータを代入する。
!> keisuu_Class_bunchouで使う手続き。
    subroutine shoki_data_dainyuu(self, namae, doodson_no, n_list, m_list, cp_list, sp_list, cm_list, sm_list)
        class(keisuu_Class_bunchou), intent(inout) :: self
        character(len=*), intent(in) :: namae
        real(8), intent(in) :: doodson_no
        integer, intent(in) :: n_list(:), m_list(:)
        real(8), intent(in) :: cp_list(:), sp_list(:), cm_list(:), sm_list(:)

        real(8) :: work_val!位相計算の6成分を計算するための一時的な変数。

        ! 分潮名とDoodson番号を保存
        self%name = namae
        self%doodson = doodson_no
        
        ! 配列のサイズを取得して num_terms に保存
        self%num_terms = size(n_list)

        ! 判明したサイズで各配列をメモリ確保
        allocate(self%int_n_Pnm(self%num_terms), self%int_m_Pnm(self%num_terms))
        allocate(self%dc_plus(self%num_terms), self%ds_plus(self%num_terms))
        allocate(self%dc_minus(self%num_terms), self%ds_minus(self%num_terms))

        ! 引数で渡されたデータをクラス内の配列にコピー（代入）
        self%int_n_Pnm = n_list
        self%int_m_Pnm = m_list
        self%dc_plus = cp_list
        self%ds_plus = sp_list
        self%dc_minus = cm_list
        self%ds_minus = sm_list



        ! --- Doodson番号 (abc.def) を 6つの実数係数にデコード ---
        !abc.defを格納する6成分は、(a,b-5,c-5,d-5,e-5,f-5)である。
        work_val = self%doodson
        ! 各桁を抽出しつつ、実数として格納
        self%hairetsu_n_doodson(1) = dble(int(work_val / 100.0d0))
        self%hairetsu_n_doodson(2) = dble(int(mod(work_val, 100.0d0) / 10.0d0)) - 5.0d0
        self%hairetsu_n_doodson(3) = dble(int(mod(work_val, 10.0d0))) - 5.0d0
        
        ! 小数点以下
        work_val = mod(self%doodson * 1000.0d0 + 0.5d0, 1000.0d0)!def.5の実数になってる。
        !読み込むとき、例えば.115の最後の5が、.1149999999999999999になる(コンピューターは2進法なので)。
        !そのため、1000倍した後0.5を足すことで、fの値を正しく処理できる。
        !今回の場合は0.5じゃなくて0.1でも十分だけど。
        self%hairetsu_n_doodson(4) = dble(int(work_val / 100.0d0)) - 5.0d0
        self%hairetsu_n_doodson(5) = dble(int(mod(work_val, 100.0d0) / 10.0d0)) - 5.0d0
        self%hairetsu_n_doodson(6) = dble(int(mod(work_val, 10.0d0))) - 5.0d0




    end subroutine shoki_data_dainyuu

!> 瞬間値のbeta(1:6)を読み込んで、瞬間的な海洋潮汐の動的補正を行うサブルーチン。
!> Bunchou_zentai_teigiで使う手続き。
subroutine keisan_CnmSnm_doutekihosei(self, beta_6seibun, hosei_Cnm_kaiyou, hosei_Snm_kaiyou)
        class(Bunchou_zentai_teigi), intent(in) :: self
        real(8), intent(in) :: beta_6seibun(1:6)           ! その瞬間の天文基本引数beta(1:6)。
        real(8), intent(out) :: hosei_Cnm_kaiyou(2:100,0:100), hosei_Snm_kaiyou(2:100,0:100) ! 海洋潮汐によるCnm,Snmの瞬間的な補正値。

        integer :: int_i

        !いらないかもだけど初期化。
        hosei_Cnm_kaiyou = 0.0d0
        hosei_Snm_kaiyou = 0.0d0

        ! 2. 読み込まれている分潮の数（通常36個）だけループを回す
        do int_i = 1, self%kosuu_bunchou
            ! 3. 各分潮インスタンスで、それぞれの寄与分を計算してhosei_Cnm_kaiyou,hosei_Snm_kaiyouに足す。
            !    個別の分潮クラス keisuu_Class_bunchouのkeisan_hoseichi_delta_CnmSnmが実行される
            call self%bunchou_class_hairetsu(int_i)%keisan_hoseichi_delta_CnmSnm(beta_6seibun, hosei_Cnm_kaiyou, hosei_Snm_kaiyou)
        end do

end subroutine keisan_CnmSnm_doutekihosei


!> 1つの分潮による寄与分を計算し、全体の補正値配列に加算する。
!> keisuu_Class_bunchouで使う手続き。そのため、delta_Cnm_kaiyouなどはinoutにしてあり、
!> 既存値を入力として、今考えている分潮での値を足して返す。
subroutine keisan_hoseichi_delta_CnmSnm(self, in_beta_6, delta_Cnm_kaiyou, delta_Snm_kaiyou)
        class(keisuu_Class_bunchou), intent(in) :: self
        real(8), intent(in) :: in_beta_6(1:6)
        ! 呼び出し元の配列(2:100, 0:100)をそのままの添字で扱う
        real(8), intent(inout) :: delta_Cnm_kaiyou(2:, 0:), delta_Snm_kaiyou(2:, 0:)

        real(8) :: theta, arg_cos, arg_sin
        integer :: int_k, int_n, int_m
        real(8), parameter :: unit_scale = 1.0d-11 ! POTフォーマットの単位調整

        ! 1. この分潮の現在の位相 theta を計算
        ! theta = n1*beta1 + n2*beta2 + ... + n6*beta6
        theta = sum(self%hairetsu_n_doodson * in_beta_6)

        arg_cos = cos(theta)
        arg_sin = sin(theta)

        ! 2. この分潮に含まれるすべての (n, m) 項について寄与を合算
        do int_k = 1, self%num_terms
            int_n = self%int_n_Pnm(int_k)
            int_m = self%int_m_Pnm(int_k)

            !この式は未確認。
            !89/179の式(6.15)を実部、虚部に分解して実装する。
            ! IERS2010/FES2014b 準拠の合成式
            ! Delta Cnm = Σ [ (DelC+ + DelC-)cosθ + (DelS+ + DelS-)sinθ ]確認済み。
            delta_Cnm_kaiyou(int_n, int_m) = delta_Cnm_kaiyou(int_n, int_m) + ( &
                (self%dc_plus(int_k) + self%dc_minus(int_k)) * arg_cos + &
                (self%ds_plus(int_k) + self%ds_minus(int_k)) * arg_sin   &
                ) * unit_scale

            ! Delta Snm = Σ [ (DelS+ - DelS-)cosθ - (DelC+ - DelC-)sinθ ]確認済み。
            delta_Snm_kaiyou(int_n, int_m) = delta_Snm_kaiyou(int_n, int_m) + ( &
                (self%ds_plus(int_k) - self%ds_minus(int_k)) * arg_cos - &
                (self%dc_plus(int_k) - self%dc_minus(int_k)) * arg_sin   &
                ) * unit_scale
        end do

    end subroutine keisan_hoseichi_delta_CnmSnm




end module mod_ocean_tide_class