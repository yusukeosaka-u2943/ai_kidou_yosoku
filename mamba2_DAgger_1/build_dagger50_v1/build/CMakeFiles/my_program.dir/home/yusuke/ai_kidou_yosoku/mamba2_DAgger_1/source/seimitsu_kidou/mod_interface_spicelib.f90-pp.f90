# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_interface_spicelib.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_interface_spicelib.f90"
!> spicelib.libで使う関数の方の定義だけをまとめている。
!> このinterfaceを書いておくことで、コンパイル時の型チェックと、
!> 呼び出し時の変数の渡し方の問題が解決する(SPKEZR)。
!> interfaceでの引数の定義で説明をしておくとdoxygenが拾ってくれる。
!> interfaceではその中で個別にimplicit noneが必要。
module spice_interfaces
    implicit none

    

    ! CONICSの要素配列(ELTS)のインデックスを定義（可読性アップのため）。
    !後で引数はRPとかで渡すとよい。
    integer, parameter :: RP_elts = 1 !! 近点距離 (Perifocal distance)
    integer, parameter :: ECC_elts = 2 !! 離心率 (Eccentricity)
    integer, parameter :: INC_elts = 3 !! 軌道傾斜角 (Inclination)
    integer, parameter :: LNODE_elts = 4 !! 昇交点赤経 (Longitude of the ascending node)
    integer, parameter :: ARGP_elts = 5 !! 近点引数 (Argument of periapsis)
    integer, parameter :: M0_elts = 6 !! 元期における平均近点角 (Mean anomaly at epoch)
    integer, parameter :: T0_elts = 7 !! 元期 (Epoch)
    integer, parameter :: MU_elts = 8 !! 中心天体の重力定数 (Gravitational parameter)



    ! SPICELIBのサブルーチンを説明する「説明書」
    interface
        !spiceの空間軸の向きがICRF3でGCRFと同じことが分かったので、これは使わないはず。
        ! !> 座標変換行列の取得。エフェメリス時間etにおいて、from座標系の位置をto座標系に
        ! !> 変換する3×3の行列rotateを計算。
        ! subroutine pxform(from, to, et, rotate)
        !     character(len=*), intent(in)  :: from, to
        !     real(8),          intent(in)  :: et
        !     real(8),          intent(out) :: rotate(3,3)
        ! end subroutine pxform

        !> 行列m1 * ベクトルvの計算 (3x3 * 3)
        subroutine mxv(m1, vin, vout)
            implicit none
            real(8), intent(in)  :: m1(3,3)
            real(8), intent(in)  :: vin(3)
            real(8), intent(out) :: vout(3)
        end subroutine mxv

        !> 行列の転置m1^T * ベクトルvの計算 (3x3^T * 3)
        subroutine mtxv(m1, vin, vout)
            implicit none
            real(8), intent(in)  :: m1(3,3)
            real(8), intent(in)  :: vin(3)
            real(8), intent(out) :: vout(3)
        end subroutine mtxv

        !mxmt(A,B,C)はC=AB^Tを計算する。全部3次。
        subroutine mxmt(m1, m2, mout)
            implicit none
            real(8), intent(in)  :: m1(3,3)
            real(8), intent(in)  :: m2(3,3)
            real(8), intent(out) :: mout(3,3)
        end subroutine mxmt
        
        !> 天体の状態ベクトル（位置・速度）を取得する
        subroutine spkezr(targ, et, ref, abcorr, obs, starg, lt)
            implicit none
            character(len=*), intent(in)  :: targ    ! ターゲット天体名（例: 'SUN'）
            real(8),          intent(in)  :: et      ! エフェメリス時間。spice版のTDB。
            character(len=*), intent(in)  :: ref     ! 参照フレーム（例: 'J2000'）
            character(len=*), intent(in)  :: abcorr  ! 収差補正（例: 'NONE'）
            character(len=*), intent(in)  :: obs     ! 観測者（例: 'EARTH'）
            real(8),          intent(out) :: starg(6)! 状態ベクトル (x, y, z, vx, vy, vz)。位置はkm,速度はkm/s。
            real(8),          intent(out) :: lt      ! 光行差（ライトタイム）
        end subroutine spkezr

        !> 初期に呼び出す。fileで指定したファイルのデータをメモリに展開する。
        !> いちいちファイルを開くときにopen,closeしなくていいように。
        !> そのため、メインプログラムの開始直後に一回だけ実行する。
        subroutine furnsh(file)
            implicit none
            character(len=*), intent(in)  :: file
        end subroutine furnsh

        !> 天体の物理定数（定数値）を取得する
        subroutine bodvcd(bodyid, item, maxn, dim, values)
            implicit none
            integer,          intent(in)  :: bodyid   !! 天体ID (例: 399=地球, 301=月)
            character(len=*), intent(in)  :: item     !! 項目名 (例: 'GM', 'RADII')
            integer,          intent(in)  :: maxn     !! values配列の最大サイズ
            integer,          intent(out) :: dim      !! 実際に返された値の数
            real(8),          intent(out) :: values(*) !! 取得した値（配列）
        end subroutine bodvcd


        !> カレンダー表記の文字列をエフェメリス時間(ET)に変換する
        subroutine str2et(str, et)
            implicit none
            character(len=*), intent(in)  :: str !! 入力文字列 (例: '2026-02-02 12:00:00')
            real(8),          intent(out) :: et  !! 変換後のET (秒)
        end subroutine str2et

        !> 円錐曲線要素（軌道要素）から状態ベクトルを計算する
        subroutine conics(elts, et, state)
            implicit none
            real(8), intent(in)  :: elts(1:8)  !! 軌道要素配列
            real(8), intent(in)  :: et       !! 計算したい時刻
            real(8), intent(out) :: state(1:6) !! 状態ベクトル (x, y, z, vx, vy, vz)
        end subroutine conics

        !> エフェメリス時間 (ET) を UTC 文字列に変換する
        subroutine et2utc(et, format, prec, utcstr)
            implicit none
            real(8), intent(in)         :: et      ! 入力: エフェメリス時間 (J2000秒)
            character(len=*), intent(in)    :: format  ! 入力: フォーマット ('C', 'ISOC' など)
            integer, intent(in)         :: prec    ! 入力: 秒の小数点以下の桁数
            character(len=*), intent(out)   :: utcstr  ! 出力: UTC文字列
        end subroutine et2utc



        !> UNITIM: 時刻系間の変換を行う。
        function unitim(epoch, insys, outsys) result(res)
            implicit none
            real(8),          intent(in) :: epoch  !! 変換元の時刻 (秒)
            character(len=*), intent(in) :: insys  !! 入力の時刻系名 (例: 'TAI')
            character(len=*), intent(in) :: outsys !! 出力の時刻系名 (例: 'TDB')
            real(8)                      :: res    !! 変換後の時刻 (秒)
        end function unitim


        !> rvからケプラー要素を計算するサブルーチンだけど、out_elts自体は完全には
        !> ケプラー要素ではないので変換が必要。
        subroutine oscelt(vec_rv,time,mu_GM_km3s2, out_elts)
            implicit none
            real(8), intent(in) :: vec_rv(1:6),time,mu_GM_km3s2
            real(8), intent(out) :: out_elts(1:8)           
        end subroutine oscelt

    end interface

end module spice_interfaces
