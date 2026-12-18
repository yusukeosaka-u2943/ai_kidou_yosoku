!> test_sungravity.f90を部分ごとにサブルーチン化。統合した軌道計算kidoukeisan_tougou.f90で使う。
!> 計算初期値の時刻(UTC)、ケプ6をGCRF座標系、TCGに変換する。
!> 初期値を与えるたびに実行する。
!> モジュール名を変更した。土星までを全部含むので。
module StarsGravity_calc
    !use teisuu_Stars!太陽と月と水金火木土のGMの値の変数。
    !use spice_interfaces!spicelib.libの関数の型をinterfaceで定義。コンパイル時の型チェックのため。



    implicit none

!↓内惑星に対する重力も考え、さらに惑星ごとに摂動として考慮するかをonoffする。
!そのため、クラスを使って各天体の影響を個別に処理する。太陽、月に対する
!既存サブルーチンをコピペしてもいいんだけど、修正が必要な時のことを考え、
!またonoffの手間を考えて、クラスを使うことにした。
!各天体の重力摂動の力の計算サブルーチンに対する抽象インターフェース。
    !加速度がinoutになっているのは、このサブルーチンで計算した値を、逐次足すため。
    !個別の天体の加速度を計算するだけにして、後で足すようにする方法もある。でも、
    !天体の数が決まっていない状況で後で足す形のプログラムにするのはちょっと面倒。
    abstract interface
        subroutine StarsG_keisan(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
            real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
            real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        end subroutine StarsG_keisan
    end interface

!重力摂動のサブルーチンと同じ引数構造のサブルーチンに対する関数ポインターだけを持つ
!クラスの定義。
type :: Class_jyuuryoku_pointer_tentai
        procedure(StarsG_keisan), pointer, nopass :: pointer_StarsG => null()
end type Class_jyuuryoku_pointer_tentai

!この辺も並列化で問題になる。
!このクラスのインスタンス、の配列を定義する。配列の大きさは摂動で考慮する天体の数。
type(Class_jyuuryoku_pointer_tentai), allocatable :: active_Stars(:)
integer :: n_active = 0!配列の大きさ定義に使うので、念のため初期化しておく。
!↑変更ここまで。


contains


    !水星の重力摂動ラッパー
    subroutine calc_Mercury_GCRFTCG(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
        use teisuu_Stars, only : gm_Mercury_ICRF3TDBsp_km3s2
        use teisuu_EG, only : str_Mercury
        real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
        real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        call calc_tentai_generic_GCRFTCG(str_Mercury,gm_Mercury_ICRF3TDBsp_km3s2,&
        &time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
    end subroutine calc_Mercury_GCRFTCG

    !金星の重力摂動ラッパー
    subroutine calc_Venus_GCRFTCG(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
        use teisuu_Stars, only : gm_Venus_ICRF3TDBsp_km3s2
        use teisuu_EG, only : str_Venus
        real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
        real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        call calc_tentai_generic_GCRFTCG(str_Venus,gm_Venus_ICRF3TDBsp_km3s2,&
        &time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
    end subroutine calc_Venus_GCRFTCG


    !火星の重力摂動ラッパー
    subroutine calc_Mars_GCRFTCG(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
        use teisuu_Stars, only : gm_Mars_ICRF3TDBsp_km3s2
        use teisuu_EG, only : str_Mars
        real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
        real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        call calc_tentai_generic_GCRFTCG(str_Mars,gm_Mars_ICRF3TDBsp_km3s2,&
        &time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
    end subroutine calc_Mars_GCRFTCG    

    !木星の重力摂動ラッパー
    subroutine calc_Jupiter_GCRFTCG(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
        use teisuu_Stars, only : gm_Jupiter_ICRF3TDBsp_km3s2
        use teisuu_EG, only : str_Jupiter
        real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
        real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        call calc_tentai_generic_GCRFTCG(str_Jupiter,gm_Jupiter_ICRF3TDBsp_km3s2,&
        &time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
    end subroutine calc_Jupiter_GCRFTCG

 
    !土星の重力摂動ラッパー
    subroutine calc_Saturn_GCRFTCG(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
        use teisuu_Stars, only : gm_Saturn_ICRF3TDBsp_km3s2
        use teisuu_EG, only : str_Saturn
        real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
        real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        call calc_tentai_generic_GCRFTCG(str_Saturn,gm_Saturn_ICRF3TDBsp_km3s2,&
        &time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
    end subroutine calc_Saturn_GCRFTCG

    !太陽の重力摂動ラッパー
    subroutine calc_Sun_GCRFTCG(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
        use teisuu_Stars, only : gm_Sun_ICRF3TDBsp_km3s2
        use teisuu_EG, only : str_Sun
        real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
        real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        call calc_tentai_generic_GCRFTCG(str_Sun,gm_Sun_ICRF3TDBsp_km3s2,&
        &time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
    end subroutine calc_Sun_GCRFTCG

    !月の重力摂動ラッパー
    subroutine calc_Moon_GCRFTCG(time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
        use teisuu_Stars, only : gm_Moon_ICRF3TDBsp_km3s2
        use teisuu_EG, only : str_Moon
        real(8), intent(in)    :: time_TDBsp, vec_sat_ICRFTDBsp(1:3)
        real(8), intent(inout) :: kasokudo_GCRFTCG(1:3)
        call calc_tentai_generic_GCRFTCG(str_Moon,gm_Moon_ICRF3TDBsp_km3s2,&
        &time_TDBsp, vec_sat_ICRFTDBsp, kasokudo_GCRFTCG)
    end subroutine calc_Moon_GCRFTCG




! !> GCRFTCG系のケプラー要素を入力とし、同じくGCRFTCGでの位置と速度に変換。
! subroutine ini_kp6_to_rv_GCRF_TCG(Kp6, initial_StateVector)
!     use spice_interfaces, only : conics
!     use teisuu_EG, only : para_mu_km3s2_GCRFTCG
!     !STR2ET,conicsはspicelib.libにある。
    
!     !character(len=128), intent(in) :: sub_utc !計算したい時刻。文字列で、'2026-01-28T12:00:00'こんな形式にしておく。

!     !入力のケプラー要素。普段使っているのと違うので注意。
!     real(8), intent(in) :: Kp6(1:6)
!     !Kp6(1)=a長半径(km)
!     !Kp6(2)=e離心率
!     !Kp6(3)=i軌道傾斜角(rad)
!     !Kp6(4)=Omega昇交点赤経(rad)
!     !Kp6(5)=omega近地点引数(rad)
!     !Kp6(6)=M0計算開始時刻(utc)での平均近点角(rad)


!     !real(8),intent(out) :: tcg1_day_temp, tcg2_day_temp !UTCを変換したTCG時間。単位「日」。
!     !tcg1は変換ソフトに応じて.0または.5で終る実数。tcg2は0以上1未満。
    
!     !設定した初期時刻でのJ2000座標系での初期位置と速度。単位はkm,km/s。
!     real(8), intent(out) ::  initial_StateVector(1:6)


    
!     real(8) :: elts(1:8)
!     ! elts(1)近点距離Perifocal distance ($r_p$)$km$
!     ! elts(2)離心率Eccentricity ($e$)なし
!     ! elts(3)軌道傾斜角Inclination ($i$)ラジアン
!     ! elts(4)昇交点赤経Longitude of ascending node ($\Omega$)ラジアン
!     ! elts(5)近点引数Argument of periapsis ($\omega$)ラジアン
!     ! elts(6)平均近点離角Mean anomaly at epoch ($M_0$)ラジアン
!     ! elts(7)元期（エポック）Epoch of elements ($T_0$)TDB（秒）基準にする時間。M0を定義する時間、と言ってもいい。
!     ! 今は、初期条件での位置と速度を出すだけなので0.0d0を代入すればよい。
!     ! elts(8)重力定数Gravitational parameter ($\mu$)$km^3/s^2$。今はegm2008準拠でWGS84の値を使う。

!     !地球近傍での軌道計算はTDBでは行わない。
!     ! ! 2. UTCをエフェメリス時間EphemerisTime(TDB)に変換
!     ! !この処理は少し重いので、初期時刻での一回だけこれを実行し、以降は
!     ! !etに実数としてΔtを足す。
!     ! call STR2ET(sub_utc, EpTime)

!     !utc='2026-01-28T12:00:00:000000000'をTCGに変換する。整数部分tcg1と小数部分tcgに分ける。
!     !統合、で行うことにする。
!     !call henkan_utc_to_tcg(sub_utc, tcg1_day_temp, tcg2_day_temp)

!     elts(1)=Kp6(1)*(1.0d0-Kp6(2))
!     elts(2)=Kp6(2)
!     elts(3)=Kp6(3)
!     elts(4)=Kp6(4)
!     elts(5)=Kp6(5)
!     elts(6)=Kp6(6)
!     elts(7)=0.0d0!いまはelts(6)の値での位置と速度を知りたいだけなので、elts(6)を定義する時刻elts(7)、
!     !およびconicsの第二引数(経過時間)は両方とも0.0d0にしておく。

!     !ITRFTTでの値を代入してはならない。GCRF-TCG系での変換をしているので。
!     !elts(8)=para_mu_km3s2_ITRFTT !WGS84の地球のGMを代入する。この値は変わらないのでサブルーチンで代入するか悩ましい。
!     elts(8)=para_mu_km3s2_GCRFTCG

!      !出力はkm,km/s。xyz軸はGCRFの方向。
!     !conicsはspiceのサブルーチンだけど、このサブルーチンは座標系の変換をしない。
!     !そのため、どの座標系の値としてeltsを定義しているかで決まる。
!     call conics(elts, 0.0d0, initial_StateVector)    

! end subroutine ini_kp6_to_rv_GCRF_TCG


!> TDBsp(SpiceのTDB、これはIAUのTDBとは異なる)での秒に変換された入力時刻(1引)における、
!> GCRFTCG系でpos_sat_GCRFにいる人工衛星が
!> 太陽と月から受ける力SunMoonForce(GCRF-TCG)。内惑星も追加した。あとで摂動のonoffが
!> できるようにするため、各星からの力はサブルーチンとして分離する。
!> calc_StarsG_GCRFTCGからそれぞれの星のを呼び出す。
!> 単位はkg/m^2。座標系はGCRF-TCGでのxyz。
!> ICRF3とGCRFはxyz軸の向きは同一である。しかしspiceではICRF3-TDBspがセットであり、自分の計算では
!> GCRF-TCGがセットである。そのため、1mの定義がICRF3-TDBspとGCRF-TCGで違う。
!> 入力引数のpos_Sat_GCRFTCGを一度ICRF3TDBspに直す。
subroutine calc_StarsG_GCRFTCG(in_TDBsp_sec, pos_sat_GCRFTCG,StarsForce_GCRFTCG)
    use teisuu_EG, only : para_LG
    !gm_sun,gm_moonはteisuuのモジュールに置いておいて。ここではuseする。値はBODVCDで計算。
    real(8), intent(in) :: in_TDBsp_sec,pos_sat_GCRFTCG(1:3)
    real(8), intent(out) :: StarsForce_GCRFTCG(1:3)

    !GCRFTCG→ICRFTDBspに変換した衛星の位置。
    real(8) :: pos_sat_ICRFTDBsp(1:3)

    integer :: i_body

    !人工衛星の位置(地球重心からの座標)をICRFTDBspに直す。
    !TCG→TDBspは、TDBspとTTの比率が平均的には1であることから、
    !IERS Conventions (2010).pdfの(4.15)と同じ式でよい。
    !この変換式は確認済20260403。d TT/ d TCG=1-LGの定義から計算。
    pos_sat_ICRFTDBsp=pos_sat_GCRFTCG*(1.0d0-para_LG)


    !各天体による力を計算する。
    !まず初期化。
    StarsForce_GCRFTCG=0.0d0
    !ここのn_activeの使い方、並列化ではよくないっぽい。
    do i_body = 1, n_active
        ! ここで calc_Mercury_GCRFTCG 等が順番に呼ばれる
        ! StarsForce_GCRFTCGはintent(inout)なので、各天体の寄与が順次足される。
        call active_Stars(i_body)%pointer_StarsG(in_TDBsp_sec, pos_sat_ICRFTDBsp, StarsForce_GCRFTCG)
    end do
    
  
end subroutine calc_StarsG_GCRFTCG


!> 天体の重力摂動を計算する。人工衛星の座標はICRFTDBspに変換したものを渡す。
!> value_GM_ICRF3TDBspは計算する天体のGM。重力の計算をする前に値を格納しておくこと。
!> kasokudo_G_GCRFTCGは、既に計算した加速度を入力し、ここで計算した値を足して出力する。
subroutine calc_tentai_generic_GCRFTCG(text_ID,value_GM_ICRF3TDBsp,in_TDBsp_sec, pos_sat_ICRFTDBsp,kasokudo_G_GCRFTCG)
    use spice_interfaces, only : SPKEZR
    use teisuu_EG, only : para_LG
    !gm_sun,gm_moonはteisuuのモジュールに置いておいて。ここではuseする。値はBODVCDで計算。
    character(len=*), intent(in) :: text_ID
    real(8), intent(in) :: value_GM_ICRF3TDBsp,in_TDBsp_sec,pos_sat_ICRFTDBsp(1:3)
    real(8), intent(inout) :: kasokudo_G_GCRFTCG(1:3)

    real(8) :: lt
    real(8) :: state_tentai(1:6)
    real(8) :: pos_tentai_ICRFTDBsp(1:3)
    real(8) :: acc_tentai_ICRFTDBsp(1:3)
    real(8) :: r_tentai_sat(1:3)
    real(8) :: d_tentai!,d_tentai_sat
    real(8) :: val_q,val1hikuq32,val_fq

    !use spice_interfacesをしたので文字をそのまま引数にしてよい。
    !SPKEZR(spicetoolkitのサブルーチン)の第二引数の時間は、TDBの秒。
    !太陽の位置と速度を取得。10=SUN。これまでは'SUN'と書いていたが、'10'で行けるらしいので
    !こっちにする。GMの計算と合わせるため。とくに惑星で重心系か本体だけかの区別が必要で、
    !名前だけだと本体だけになる。
    call SPKEZR(text_ID, in_TDBsp_sec, 'J2000', 'NONE', 'EARTH', state_tentai, lt)
    !位置だけを抽出。
    pos_tentai_ICRFTDBsp = state_tentai(1:3)


    !↓ここは、ICRF3TDBspでの計算。
    ! 天体による摂動加速度の計算。
    ! 地球から天体への距離。
    d_tentai = norm2(pos_tentai_ICRFTDBsp)
    ! 衛星から天体へのベクトルと距離。
    r_tentai_sat = pos_tentai_ICRFTDBsp - pos_sat_ICRFTDBsp
    !d_tentai_sat = norm2(r_tentai_sat)

    ! 潮汐項の加速度公式: a = GM * ( (r_sat_sun / d_sat_sun^3) - (r_sun / d_sun^3) )
    !acc_tentai_ICRFTDBsp = value_GM_ICRF3TDBsp* ( r_tentai_sat / (d_tentai_sat**3) - pos_tentai_ICRFTDBsp / (d_tentai**3) )
    !桁落ちの可能性があるので、この式のままでは実装しない。

    !qの値を計算。
    val_q=(2.0d0*dot_product(pos_sat_ICRFTDBsp,pos_tentai_ICRFTDBsp)&
    &-dot_product(pos_sat_ICRFTDBsp,pos_sat_ICRFTDBsp))/d_tentai**2
    
    !(1-q)^{3/2}
    val1hikuq32=(1.0d0-val_q)*sqrt(1.0d0-val_q)

    val_fq=val_q*(3.0d0-3.0d0*val_q+val_q**2)/(val1hikuq32*(1.0d0+val1hikuq32))

    acc_tentai_ICRFTDBsp = (value_GM_ICRF3TDBsp/d_tentai**3)&
    &*(val_fq*(r_tentai_sat)-pos_sat_ICRFTDBsp)
    
    !↑ここは、ICRF3TDBspでの計算。

    !ICRFTDBspからGCRFTCGに変換して、このサブルーチンは完了。
    !値の変換なのか、単位の変換なのかを注意すること。
    !この変換は確認した20260403。
    !天体を限定しない汎用化した際、加速度をinoutにして、
    !新しく計算したものを足す形に変更した。
    kasokudo_G_GCRFTCG=kasokudo_G_GCRFTCG+acc_tentai_ICRFTDBsp*(1.0d0-para_LG)

end subroutine calc_tentai_generic_GCRFTCG

!> 将来的には入力ファイルから、各天体の使用の有無を論理変数で与える。
!> それを入力として、使う天体だけを関数ポインターで配列にしておく。
subroutine shokisettei_jyuuryoku_tentai(use_Sun, use_Moon, use_Mercury, use_Venus, use_Mars, use_Jupiter, use_Saturn)
    logical,intent(in) :: use_Sun, use_Moon, use_Mercury, use_Venus, use_Mars, use_Jupiter, use_Saturn
    integer :: int_i

    ! 1. まず、ONになっている天体の総数を数える。
    n_active = 0
    if (use_Sun)     n_active = n_active + 1
    if (use_Moon)    n_active = n_active + 1
    if (use_Mercury) n_active = n_active + 1
    if (use_Venus)   n_active = n_active + 1
    if (use_Mars)    n_active = n_active + 1
    if (use_Jupiter) n_active = n_active + 1
    if (use_Saturn)  n_active = n_active + 1

    ! 2. 数えた値でインスタンス配列を確保（allocate）
    ! ※ n_active = 0 の場合は、計算を行わない（エラー回避のためif文があると安全）
    if (n_active > 0) then
        if (allocated(active_Stars)) deallocate(active_Stars)
        allocate(active_Stars(1:n_active))

        ! 3. 配列の先頭から順番に、ONの天体だけを関数ポインターとして詰め込む
        int_i = 0
        if (use_Sun) then
            int_i = int_i + 1
            active_Stars(int_i)%pointer_StarsG => calc_Sun_GCRFTCG
        end if

        if (use_Moon) then
            int_i = int_i + 1
            active_Stars(int_i)%pointer_StarsG => calc_Moon_GCRFTCG
        end if

        if (use_Mercury) then
            int_i = int_i + 1
            active_Stars(int_i)%pointer_StarsG => calc_Mercury_GCRFTCG
        end if

        if (use_Venus) then
            int_i = int_i + 1
            active_Stars(int_i)%pointer_StarsG => calc_Venus_GCRFTCG
        end if

        if (use_Mars) then
            int_i = int_i + 1
            active_Stars(int_i)%pointer_StarsG => calc_Mars_GCRFTCG
        end if

        if (use_Jupiter) then
            int_i = int_i + 1
            active_Stars(int_i)%pointer_StarsG => calc_Jupiter_GCRFTCG
        end if

        if (use_Saturn) then
            int_i = int_i + 1
            active_Stars(int_i)%pointer_StarsG => calc_Saturn_GCRFTCG
        end if
    end if

end subroutine shokisettei_jyuuryoku_tentai


end module StarsGravity_calc
