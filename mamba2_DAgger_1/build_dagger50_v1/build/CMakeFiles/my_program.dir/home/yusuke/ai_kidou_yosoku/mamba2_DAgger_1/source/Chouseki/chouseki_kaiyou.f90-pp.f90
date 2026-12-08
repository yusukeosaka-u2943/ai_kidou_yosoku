# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Chouseki/chouseki_kaiyou.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Chouseki/chouseki_kaiyou.f90"
!> 海洋潮汐による地球重力係数への補正を計算する。
!> 内容は理解しきれてないけど、IERSなどの記述と整合していることは確認した。
!> サブルーチンについて、FAL,FALP,FA,FAD,FAOM,GMSTが意図通りの関数であることは確認。
!> tau,s,h,p,N',psの計算があるHPおよびpdfと一致していることは確認。
!> Anpがmod 2piであることも確認。
module sub_chouseki_kaiyou
    !use mod_sofa
    implicit none
    
contains
    
!> 2分割したttとut1を引数とする。
!> 海洋潮汐において唯一時間に依存するベクトルbeta(1:6)を計算する。
subroutine calc_chouseki_kaiyou_beta6(in_tt1,in_tt2,in_ut11,in_ut12,beta6)
    use mod_sofa, only : iau_FAL03,iau_FALP03,iau_FAF03,iau_FAD03,iau_FAOM03,iau_GMST06,iau_Anp
    use teisuu_EG, only : pi, JulianDate_J2000,henkan_century_to_day
    real(8), intent(in) :: in_tt1,in_tt2,in_ut11,in_ut12
    real(8), intent(out) :: beta6(1:6)

real(8) :: moon_mean_anomaly_l_rad,sun_mean_anomaly_lprime_rad,&
&moon_mean_argument_F_rad,moon_mean_elongation_D_rad,moon_LAN_Omega_rad

real(8) :: moon_mean_long_s_rad,sun_mean_long_h_rad,&
&moon_perigee_long_p_rad,sun_perigee_long_ps_rad

real(8) :: val_gmst

real(8) :: tt_Juliancentury   


tt_Juliancentury=((in_tt1 - JulianDate_J2000) + in_tt2)/henkan_century_to_day

    ! 2. 各引数を個別に取得
    !SOFAのソースを見ると、引数は
!TDB, Julian centuries since J2000.0と書いてあるが、その下にTTでもいいと書いてある。
!この引数は、TTのユリウス世紀。
!20260531。FAL,FALP,FADはsofaの記述との一致を確認した。
!IERS Conventions (2010).pdfの67/179の(5.43)に説明がある。
moon_mean_anomaly_l_rad=iau_FAL03(tt_Juliancentury)   ! 月の平均近点離角
sun_mean_anomaly_lprime_rad=iau_FALP03(tt_Juliancentury)  ! 太陽の平均近点離角
moon_mean_argument_F_rad=iau_FAF03(tt_Juliancentury)   ! 月の平均引数
moon_mean_elongation_D_rad=iau_FAD03(tt_Juliancentury)   ! 月の平均離角
moon_LAN_Omega_rad = iau_FAOM03(tt_Juliancentury)  ! 月の昇交点黄経

!↓四つの式は、https://pytmd.readthedocs.io/en/latest/background/Astronomy.htmlと確認した。
!BScThesis-VitaliMueller(Orbit Simulation Toolkit).pdfの59/103でも確認した。
! s (月の平均黄経)
moon_mean_long_s_rad = moon_mean_argument_F_rad + moon_LAN_Omega_rad
! h (太陽の平均黄経)
sun_mean_long_h_rad = moon_mean_long_s_rad - moon_mean_elongation_D_rad
! p (月の近地点の平均黄経)
moon_perigee_long_p_rad = moon_mean_long_s_rad - moon_mean_anomaly_l_rad
! ps (太陽の近地点の平均黄経)
sun_perigee_long_ps_rad = sun_mean_long_h_rad - sun_mean_anomaly_lprime_rad
!↑この四つの式。

!ユリウス日の二分割ut1,ttで。
val_gmst = iau_GMST06(in_ut11, in_ut12, in_tt1, in_tt2)

!betaの計算。
! beta(1) : 平均太陰時 tau = GMST + PI - s
! ※ PIを加算するのは、GMSTが正午ではなく真夜中を起点とする平均太陰時 tau に変換するためです。
!https://www.vimu.de/thesis/BScThesis-VitaliMueller.pdf、
!BScThesis-VitaliMueller(Orbit Simulation Toolkit).pdfの59/103。
beta6(1) = iau_Anp(val_gmst + pi - moon_mean_long_s_rad)
! beta(2) : 月の平均黄経 s
beta6(2) = iau_Anp(moon_mean_long_s_rad)
! beta(3) : 太陽の平均黄経 h
beta6(3) = iau_Anp(sun_mean_long_h_rad)
! beta(4) : 月の近地点の平均黄経 p
beta6(4) = iau_Anp(moon_perigee_long_p_rad)
! beta(5) : 月の昇交点黄経の負値 N' = -Omega
! ※ Doodsonの定義に従い、西向きを正とするために符号を反転させます。
beta6(5) = iau_Anp(-moon_LAN_Omega_rad)!これも確認。
! beta(6) : 太陽の近地点の平均黄経 ps
beta6(6) = iau_Anp(sun_perigee_long_ps_rad)



end subroutine calc_chouseki_kaiyou_beta6



end module sub_chouseki_kaiyou
