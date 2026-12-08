# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Chouseki/chouseki_doutekihosei_kotai_kyoku_EG.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Chouseki/chouseki_doutekihosei_kotai_kyoku_EG.f90"
!> 地球の動的補正(つまり潮汐)による、Cnm,Snmの変動を計算する。
!> 固体潮汐、極潮汐はこれで済ませる。海洋潮汐は手間がかかるようなので別ファイルを作る。
!> 極潮汐は、2010年以降で使える計算式を使っている。プログラム本体の最初の方で
!> 計算開始時刻が2010年以降であることを確認するようにする(実装まだ)。
module calc_chouseki_kotai_kyoku

    use mod_sofa
    !use spice_interfaces


    use teisuu_EG!複素数と、Love数。

    use teisuu_Stars


    implicit none
    
contains
    
    !> sub_calc_chouseki_kotai_kyokuを分離した。
    !> 固体地球潮汐のサブルーチンと、固体地球極、海洋極のサブルーチンの二つに。
    !> これは固体地球潮汐。 
    !> 太陽、月の位置は色んな所で使うので他で計算してITRFTTに変換して引数として渡す。
    !> 回転行列in_R_GCRFTCG_to_ITRFTTも不要になった。
    !> 82/179の式(6.6)。
    subroutine sub_calc_chouseki_kotaichikyuu( &
        &pos_sun_ITRFTT_km,pos_moon_ITRFTT_km,&
        &out_Delta_kotai_Cnm, out_Delta_kotai_Snm)
        use mod_Pnm_tokutei_nm_dake!Pnmのnmでの値だけを計算calc_Pnm_dake。
        !use teisuu_EG, only : imag_unit
        !real(8),intent(in) :: in_tt1,in_tt2!計算したい瞬間。極潮汐で使う。単位は日。
        !固体潮汐では太陽、月の位置と回転行列Rなどで影響が決まるから、時間の変数を直接は使ってない。
        !real(8),intent(in) :: in_xp_rad,in_yp_rad
        !real(8),intent(in) :: in_pos_sun_ITRFTT(1:3),in_pos_Moon_ITRFTT(1:3)
        !real(8),intent(in) :: in_R_GCRFTCG_to_ITRFTT(1:3,1:3)!GCRFTCGからITRFTTへの座標軸を表す回転行列。
        real(8), intent(out) :: out_Delta_kotai_Cnm(2:4,0:3), out_Delta_kotai_Snm(2:4,0:3)

        !↓固体潮汐の計算用。
        !固体潮汐による変化は配列Delta_kotai_Cnm(2:4,0:3)およびDelta_kotai_Snm(2:4,0:3)で定義しておく。
        !ここで呼び出すたびに0を初期値として代入する。

        real(8),intent(in) :: pos_sun_ITRFTT_km(1:3),pos_moon_ITRFTT_km(1:3)
        real(8) :: dis_star(2:3)
        real(8) :: cosgamma(2:3)
        real(8) :: lambda(2:3)
        integer :: int_n,int_m,int_s!int_sは太陽と月の足し算に使う。

        complex(8) :: temp_sum,temp_sum_n2,temp_sum_n3,temp_sum_n4
        real(8) :: out_Pnm!この規格化がIERSconventionと同じかは確認が必要。
        !↑固体潮汐の計算用。


!固体潮汐の計算を行う。
!まず動的補正項を0にする。
out_Delta_kotai_Cnm=0.0d0
out_Delta_kotai_Snm=0.0d0

    !太陽と月の座標、pos_sun_ICRFTDBsp(1:3),pos_moon_ICRFTDBsp(1:3)は
    !ICRFTDBspで計算した。単位はkm。まずこれをGCRFTCGに直して、そのあとで
    !ITRFTTに直す。ICRFTDBsp→GCRFTCGでは、xyz成分は同じ。1mのスケールは違う。
    !でもそのあとITRFTTに変換するので、スケール変換を二度施すと結局1倍になる。
    !結局ICRFTDBsp→ITRFTTの変換は、GCRF→ITRFの変換行列を掛けるだけでいい。

    !ITRFTTで渡すので変換不要。
    ! !行列mとベクトルvをかけている、m×vという意味っぽい(エックスxではなく掛ける×)。
    ! call mxv(in_R_GCRFTCG_to_ITRFTT,in_pos_sun_ITRFTT,pos_sun_ITRFTT_km)
    ! call mxv(in_R_GCRFTCG_to_ITRFTT,in_pos_Moon_ITRFTT,pos_moon_ITRFTT_km)

    !IERS Conventions (2010).pdfの82/179の式(6.6)に基づいて実装する。
    !式(6.6)のPhiに対するsin Phi=cos gamma、gammaは天頂角。lambdaは方位角でよい。


    !ITRFTTでの太陽、月のGMを、地球のGMで割った値の配列を
    !gm_sunmoon_ratio_to_Earth(2:3)の配列にした。2が太陽、3が月。
    !地球のGM、半径はpara_mu_km3s2_ITRFTT=3.986004415d5、hankei_earth_ITRFTT=6378.1363d0で、これはteisuu_EGにある。

    !太陽のcosgamma,lambda。
    dis_star(2)=norm2(pos_sun_ITRFTT_km)
    cosgamma(2)=pos_sun_ITRFTT_km(3)/dis_star(2)!天頂角のcos。この値はz/rである。
    lambda(2)=atan2(pos_sun_ITRFTT_km(2),pos_sun_ITRFTT_km(1)) !方位角λ。tan λ=y/x。というか、x=rcosλ、y=rsinλになるようになってる。

    !月のcosgamma,lambda。
    dis_star(3)=norm2(pos_moon_ITRFTT_km)   
    cosgamma(3)=pos_moon_ITRFTT_km(3)/dis_star(3)!天頂角のcos。この値はz/rである。
    lambda(3)=atan2(pos_moon_ITRFTT_km(2),pos_moon_ITRFTT_km(1)) !方位角λ。tan λ=y/x。というか、x=rcosλ、y=rsinλになるようになってる。




    int_n=2
    Loop_M2: do int_m = 0, int_n
           temp_sum=(0.0d0,0.0d0)

           do int_s = 2, 3

            call calc_Pnm_tokutei_nm_dake(int_n,int_m,cosgamma(int_s),out_Pnm)

            temp_sum=temp_sum+gm_sunmoon_ratio_to_Earth(int_s)*&
            &(R_e_earth_km/dis_star(int_s))**(int_n+1)*&
            &out_Pnm*exp(-imag_unit*dble(int_m)*lambda(int_s))
           end do
    
           temp_sum_n2=temp_sum*Love_k2_anel(int_m)/dble(2*int_n+1)
           temp_sum_n4=temp_sum*Love_k2plus_for_n4_anel(int_m)/dble(2*int_n+1)

           !C2m,S2mに対する補正。ΔC2m-iΔS2mの形なので。
           out_Delta_kotai_Cnm(int_n,int_m)=real(temp_sum_n2,8)
           out_Delta_kotai_Snm(int_n,int_m)=-aimag(temp_sum_n2)

           !C4m,S4mに対する補正。式(6.7)による。
           out_Delta_kotai_Cnm(4,int_m)=real(temp_sum_n4,8)
           out_Delta_kotai_Snm(4,int_m)=-aimag(temp_sum_n4)

    end do Loop_M2


    int_n=3
    Loop_M3: do int_m = 0, int_n
           temp_sum=(0.0d0,0.0d0)

           do int_s = 2, 3

            call calc_Pnm_tokutei_nm_dake(int_n,int_m,cosgamma(int_s),out_Pnm)

            temp_sum=temp_sum+gm_sunmoon_ratio_to_Earth(int_s)*&
            &(R_e_earth_km/dis_star(int_s))**(int_n+1)*&
            &out_Pnm*exp(-imag_unit*dble(int_m)*lambda(int_s))
           end do
    
           temp_sum_n3=temp_sum*Love_k3_ela(int_m)/dble(2*int_n+1)


           !C3m,S3mに対する補正。ΔC3m-iΔS3mの形なので。
           out_Delta_kotai_Cnm(int_n,int_m)=real(temp_sum_n3,8)
           out_Delta_kotai_Snm(int_n,int_m)=-aimag(temp_sum_n3)


    end do Loop_M3


    end subroutine sub_calc_chouseki_kotaichikyuu





    !> 固体地球極、海洋極の潮汐だけを扱う。
    !> xp,ypの瞬間値とその瞬間の平均値から計算したm1,m2を引数にしているので、時間自体は引数にしてない。
    pure subroutine sub_calc_chouseki_kotaichikyuu_kaiyou_kyoku(&
        &in_val_m1_rad,in_val_m2_rad,out_Delta_kyoku_C21,out_Delta_kyoku_S21)
        use teisuu_EG, only :  henkan_radian_to_secondofarc
        !real(8),intent(in) :: in_tt1,in_tt2!計算したい瞬間。極潮汐で使う。単位は日。
        !m1,m2は115/179の(7.24)。
        real(8),intent(in) :: in_val_m1_rad,in_val_m2_rad
        real(8),intent(out) :: out_Delta_kyoku_C21,out_Delta_kyoku_S21

        !94/179の補正式。固体地球極潮汐の補正はこの二つだけを扱う。高次の項も多分あるんだろうけど小さいのかな？
        out_Delta_kyoku_C21=-1.333d-9*henkan_radian_to_secondofarc*(in_val_m1_rad + 0.0115d0*in_val_m2_rad)
        out_Delta_kyoku_S21=-1.333d-9*henkan_radian_to_secondofarc*(in_val_m2_rad - 0.0115d0*in_val_m1_rad)

        !94/179の補正式。海洋極潮汐の補正も(n,m)=(2,1)だけを扱う。
        out_Delta_kyoku_C21=out_Delta_kyoku_C21-2.1778d-10*henkan_radian_to_secondofarc*(in_val_m1_rad - 0.01724d0*in_val_m2_rad)
        out_Delta_kyoku_S21=out_Delta_kyoku_S21-1.7232d-10*henkan_radian_to_secondofarc*(in_val_m2_rad - 0.03365d0*in_val_m1_rad)

    end subroutine sub_calc_chouseki_kotaichikyuu_kaiyou_kyoku    

!> 極運動xp,ypの時間平均値bar{x}_p,bar{y}_pの計算。115/179の(7.25)。
!> 固体地球極、海洋極の潮汐のサブルーチンにあったものを独立させた。この平均値は
!> 81/179の式(6.5)でも使う。
!> ユリウス年(J2000.0を起点にしている)
subroutine keisan_heikin_xpyp(in_tt1, in_tt2, now_TT_year,out_heikin_xp_rad, out_heikin_yp_rad)
    use teisuu_EG, only : JulianDate_J2000,henkan_year_to_day,xpbar0,xpbar1,ypbar0,ypbar1,henkan_radian_to_millisecondofarc
    real(8), intent(in) :: in_tt1,in_tt2
    real(8), intent(out) :: now_TT_year,out_heikin_xp_rad, out_heikin_yp_rad
    
!xp,ypの平均値は115/179の(7.25)で、
!2010年以降と以前でパラメーターが違う。ここでは2010年以降だけを実装する。

!まず、今の瞬間をJ2000.0基準での「年」になおす(ユリウス年)。
!(7.27)でのt-t0を計算していることになる。単位はTT年。
now_TT_year = ((in_tt1 - JulianDate_J2000) + in_tt2) / henkan_year_to_day

!(7.25)で計算する平均値。xpbar0などのデータは115/179。単位はラジアン。
out_heikin_xp_rad=(xpbar0+now_TT_year*xpbar1)/henkan_radian_to_millisecondofarc
out_heikin_yp_rad=(ypbar0+now_TT_year*ypbar1)/henkan_radian_to_millisecondofarc



end subroutine keisan_heikin_xpyp    


end module calc_chouseki_kotai_kyoku
