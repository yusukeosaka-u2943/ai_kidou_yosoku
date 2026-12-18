!> sofaのサブルーチンのうち、使用するもののinterfaceを定義する。
!> これで、コンパイル時の型チェックが機能する。また、sofaのソースファイルをいちいち参照しなくていい。
!> interfaceのサブルーチン、関数では個別にimplicit noneが必要。
module mod_sofa
    implicit none


    interface
    !↓20261007修正。
    !utcのカレンダー表記から二分割時間への変換。うるう秒に対応した別のサブルーチンを使うことにしたので使わなくなった。
        ! !使用の詳細はmod_sub_utc_to_tcg.f90。
        ! subroutine iau_cal2jd(iy, im, id, djm0, djm, j)
        !     implicit none
        !     integer, intent(in) :: iy, im, id
        !     double precision, intent(out) :: djm0, djm
        !     integer, intent(out) :: j
        ! end subroutine iau_cal2jd
    !cal2jdに変わるサブルーチン。これは自動的にうるう秒対応済み。
    subroutine iau_dtf2d(scale, iy, im, id, ihr, imn, sec, d1, d2, j)
        implicit none
        character(len=*), intent(in) :: scale
        integer, intent(in) :: iy, im, id, ihr, imn
        real(8), intent(in) :: sec
        real(8), intent(out) :: d1, d2
        integer, intent(out) :: j
    end subroutine iau_dtf2d
    !↑20261007修正。

    !↓20261007修正。
    subroutine iau_utcut1(utc1, utc2, dut1, ut11, ut12, j)
        implicit none
        real(8), intent(in) :: utc1, utc2, dut1
        real(8), intent(out) :: ut11, ut12
        integer, intent(out) :: j
    end subroutine iau_utcut1
    !↑20261007修正。



        !使用の詳細はmod_sub_utc_to_tcg.f90。
        subroutine iau_utctai(utc1, utc2, tai1, tai2, j)
            implicit none
            double precision, intent(in) :: utc1, utc2
            double precision, intent(out) :: tai1, tai2
            integer, intent(out) :: j
        end subroutine iau_utctai

        !使用の詳細はmod_sub_utc_to_tcg.f90。
        subroutine iau_taitt(tai1, tai2, tt1, tt2, j)
            implicit none
            double precision, intent(in) :: tai1, tai2
            double precision, intent(out) :: tt1, tt2
            integer, intent(out) :: j
        end subroutine iau_taitt

        !使用の詳細はmod_sub_utc_to_tcg.f90。
        subroutine iau_tttcg(tt1, tt2, tcg1, tcg2, int_j)
            implicit none
            double precision, intent(in) :: tt1, tt2
            double precision, intent(out) :: tcg1, tcg2
            integer,intent(out) :: int_j
        end subroutine iau_tttcg
        
        !mod_sub_tcg_to_tdb.f90で使用。
        ! TCG (Geocentric Coordinate Time) -> TT (Terrestrial Time)
        subroutine iau_tcgtt(tcg1, tcg2, tt1, tt2,int_j)
            implicit none
            real(8), intent(in)  :: tcg1, tcg2
            real(8), intent(out) :: tt1, tt2
            integer,intent(out) :: int_j
        end subroutine iau_tcgtt

        !mod_sub_tcg_to_tdb.f90で使用。
        ! TT (Terrestrial Time) -> TDB (Barycentric Dynamical Time)
        subroutine iau_tttdb(tt1, tt2, dtr, tdb1, tdb2, int_j)
            implicit none
            real(8), intent(in)  :: tt1, tt2, dtr
            real(8), intent(out) :: tdb1, tdb2
            integer,intent(out) :: int_j
        end subroutine iau_tttdb


        ! TT (Terrestrial Time) -> TAI (International Atomic Time)
        subroutine iau_tttai(tt1, tt2, tai1, tai2, j)
            implicit none
            real(8), intent(in)  :: tt1, tt2
            real(8), intent(out) :: tai1, tai2
            integer, intent(out) :: j
        end subroutine iau_tttai

        ! TAI (International Atomic Time) -> UTC (Coordinated Universal Time)
        subroutine iau_taiutc(tai1, tai2, utc1, utc2, j)
            implicit none
            real(8), intent(in)  :: tai1, tai2
            real(8), intent(out) :: utc1, utc2
            integer, intent(out) :: j
        end subroutine iau_taiutc

    !SpiceのJ2000が実はICRF3→GCRFだったことが判明したので、この部分は不要のはず。
    !     !J2000からGCRFに変換するフレームバイアス行列の計算。
    ! !> iau_bi00 の単純ラッパー
    ! !! フレームバイアス角（3つ）を返す
    ! subroutine iau_bi00(dpsibi, depsbi, dra)
    !     double precision, intent(out) :: dpsibi, depsbi, dra
    ! end subroutine iau_bi00

    ! !> iau_fw2m の単純ラッパー
    ! !! 4つの角から、J2000からGCRFに変換する3x3回転行列を作成する
    ! subroutine iau_fw2m(gamb, phib, psi, eps, rmat)
    !     double precision, intent(in)  :: gamb, phib, psi, eps
    !     double precision, intent(out) :: rmat(3,3)
    ! end subroutine iau_fw2m

    !GCRFTCGからITRFTTへの位置ベクトルの変換行列。軸を合わせるだけ。スケーリングはしない。
    !従ってrc2tは回転行列。
    subroutine iau_c2t06a(tta, ttb, uta, utb, xp, yp, rc2t)
        implicit none
        real(8), intent(in)  :: tta, ttb  ! TT (2部構成のユリウス日)
        real(8), intent(in)  :: uta, utb  ! UT1 (2部構成のユリウス日)
        real(8), intent(in)  :: xp, yp    ! 極運動 CIP (x,y) (単位: ラジアン)
        real(8), intent(out) :: rc2t(3,3) ! 回転行列 (GCRS -> ITRF)
    end subroutine iau_c2t06a

    !>ある時間軸での2時間表示を、yymmdd.の形にする。日内の時刻はfdに格納される(単位は「日」)。
    subroutine iau_jd2cal(dj1, dj2, iy, im, id, fd, j)
        implicit none
        !> 引数の型定義 (SOFA標準)
        real(8), intent(in)  :: dj1   ! ユリウス日 1 (例: 2400000.5)
        real(8), intent(in)  :: dj2   ! ユリウス日 2 (例: 経過日数)
        integer, intent(out) :: iy    ! 年 (Year)
        integer, intent(out) :: im    ! 月 (Month)
        integer, intent(out) :: id    ! 日 (Day)
        real(8), intent(out) :: fd    ! 日の端数 (Fraction of day, 0.0 to 1.0)
        integer, intent(out) :: j     ! ステータス (0:OK, -1:Error)
    end subroutine iau_jd2cal


        ! 極運動を計算するため。iau_sp00: TIO locator (s') の計算
        double precision function iau_sp00(TT_day1, TT_day2)
            implicit none
            double precision, intent(in) :: TT_day1,TT_day2
        end function iau_sp00

        ! iau_pom00: 極運動行列 (W) の作成。これの転置から、ITRFTTでの自転軸ベクトルを得る。
        subroutine iau_pom00(xp_rad, yp_rad, sp_rad, rpw)
            implicit none
            double precision, intent(in)  :: xp_rad      ! 極運動 x (ラジアン)
            double precision, intent(in)  :: yp_rad      ! 極運動 y (ラジアン)
            double precision, intent(in)  :: sp_rad      ! TIO locator s' (ラジアン)
            double precision, intent(out) :: rpw(1:3,1:3)! 極運動行列 W (3x3行列)
        end subroutine iau_pom00

        !iauの行列の掛け算だけど、MKLにあるgemmの方が早いのでそっちを使う。
        !3次だとgemmは却って遅いのでこれを使う。
        subroutine iau_RXR(mat_A, mat_B, mat_C)
            implicit none
            !入力する3x3行列。
            real(8), intent(in)  :: mat_A(1:3,1:3),mat_B(1:3,1:3)
            !C=ABの出力の行列。
            real(8), intent(out) :: mat_C(1:3,1:3)
        end subroutine iau_RXR

        !fortranでは、関数に渡す引数そのものも、関数の中で値を変えることが可能。
        !それを阻止するためにintent(in)をつけておく。
        !↓海洋潮汐の計算で使用。
        function iau_FAL03(TT_Century) result(val_out)
            implicit none
            real(8), intent(in) :: TT_Century
            real(8)  :: val_out            
        end function iau_FAL03

        function iau_FALP03(TT_Century) result(val_out)
            implicit none
            real(8), intent(in) :: TT_Century
            real(8)  :: val_out            
        end function iau_FALP03

        function iau_FAF03(TT_Century) result(val_out)
            implicit none
            real(8), intent(in) :: TT_Century
            real(8)  :: val_out            
        end function iau_FAF03
        
        function iau_FAD03(TT_Century) result(val_out)
            implicit none
            real(8), intent(in) :: TT_Century
            real(8)  :: val_out            
        end function iau_FAD03

        function iau_FAOM03(TT_Century) result(val_out)
            implicit none
            real(8), intent(in) :: TT_Century
            real(8)  :: val_out            
        end function iau_FAOM03

        function iau_GMST06(ut1a,ut1b,tta,ttb) result(val_out)
            implicit none
            real(8), intent(in) :: ut1a,ut1b,tta,ttb
            real(8)  :: val_out            
        end function iau_GMST06

        !> 変数val_inのmod 2piを計算し、0以上2pi未満の数字に変換する。
        function iau_Anp(val_in) result(val_out)
            implicit none
            real(8), intent(in) :: val_in
            real(8) :: val_out
        end function iau_Anp


! ① iau_XY06 (天極の基本座標 X, Y を算出)
        pure subroutine iau_XY06(date1, date2, x, y)
            implicit none
            real(8), intent(in)  :: date1  ! TT (Day)
            real(8), intent(in)  :: date2  ! TT (Fraction)
            real(8), intent(out) :: x      ! CIP X (radians)
            real(8), intent(out) :: y      ! CIP Y (radians)
        end subroutine iau_XY06

        ! ② iau_s06 (天極の位置に対応する起源の補正値 s を算出)
        pure function iau_s06(date1, date2, x, y) result(res)
            implicit none
            real(8), intent(in) :: date1   ! TT (Day)
            real(8), intent(in) :: date2   ! TT (Fraction)
            real(8), intent(in) :: x       ! CIP X (radians)
            real(8), intent(in) :: y       ! CIP Y (radians)
            real(8)             :: res     ! 戻り値: s (radians)
        end function iau_s06

        ! ③ iau_C2IXYS (X, Y, s から Qinv 行列を生成)
        pure subroutine iau_C2IXYS(x, y, s, rc2i)
            implicit none        
            real(8), intent(in)  :: x          ! CIP X (radians)
            real(8), intent(in)  :: y          ! CIP Y (radians)
            real(8), intent(in)  :: s          ! CIO locator s (radians)
            real(8), intent(out) :: rc2i(3,3)  ! GCRF-to-CIRF 変換行列 Qinv
        end subroutine iau_C2IXYS

        ! ④ iau_RZ (Z軸周りの回転行列 Rinv を生成)
        !rの行列に、回転分をかけるので、rはinout。
        pure subroutine iau_RZ(psi, r)
            implicit none        
            real(8), intent(in)    :: psi   ! 回転角 (ERAなど, radians)
            real(8), intent(inout) :: r(3,3) ! 入力行列をZ軸周りに回転して上書き
        end subroutine iau_RZ

        pure function iau_ERA00(dj1, dj2) result(res)
            implicit none 
            real(8), intent(in) :: dj1   ! UT1 (Day)
            real(8), intent(in) :: dj2   ! UT1 (Fraction)
            real(8)             :: res   ! 戻り値: ERA (Earth Rotation Angle, radians)
        end function iau_ERA00

        !行列を単位行列にする。
        pure subroutine iau_IR(r)
            implicit none
            real(8), intent(out) :: r(3,3) ! 出力: 単位行列に初期化される3x3倍精度実数行列
        end subroutine iau_IR

    end interface

end module mod_sofa