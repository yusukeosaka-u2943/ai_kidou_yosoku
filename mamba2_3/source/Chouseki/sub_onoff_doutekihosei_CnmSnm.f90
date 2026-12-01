!> 地球重力の動的補正をmod_def_force_dxdt.f90から独立させた。onoffを可能にするため。
module keisan_doutekihosei_CnmSnm
    implicit none
    
!> Cnm,Snmの動的補正の関数ポインターを定義するための入出力だけを定めた抽象的なサブルーチンを
!> 格納しておく抽象インターフェース。
abstract interface
    subroutine doutekihosei_CnmSnm_interface(tt1,tt2,ut11,ut12,&
        &now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad, &
        & pos_Sun_ITRFTT_km, pos_Moon_ITRFTT_km, out_keisan_Cnm, out_keisan_Snm)
        use teisuu_EG, only : max_nm
        
        real(8), intent(in) :: tt1,tt2,ut11,ut12
        real(8), intent(in) :: now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad
        real(8), intent(in) :: pos_Sun_ITRFTT_km(1:3), pos_Moon_ITRFTT_km(1:3)
        real(8), intent(out) ::  out_keisan_Cnm(2:max_nm,0:max_nm), out_keisan_Snm(2:max_nm,0:max_nm)

    end subroutine doutekihosei_CnmSnm_interface
end interface

! Cnm,Snmの動的補正の関数ポインター。メインプログラムでセットするからsaveは不要なんだけど(プログラム終了まで残るので)、精神衛生上つけとく。
procedure(doutekihosei_CnmSnm_interface), pointer,save :: pointer_doutekihosei_CnmSnm => null()


contains



!> Cnm,Snmの動的補正を考慮するかのonoffの関数ポインター分岐。
subroutine kettei_onoff_doutekihosei_CnmSnm(log_doutekihosei_CnmSnm)
    logical, intent(in) :: log_doutekihosei_CnmSnm

    if ( log_doutekihosei_CnmSnm ) then
        pointer_doutekihosei_CnmSnm=>sub_keisan_doutekihosei_CnmSnm
        else!EGM2008の値をそのまま使うとき。
        pointer_doutekihosei_CnmSnm=>dummy_sub_keisan_doutekihosei_CnmSnm
    end if

end subroutine kettei_onoff_doutekihosei_CnmSnm



!> zero-tideは瞬間的な潮汐の効果は入っていないが、永久潮汐は入っている。
!> 永久潮汐も入っていないのがtide-free。IERSのp80の表6.2のC20の値(C20_J2000_eq64、
!> これは式(6.4)の第一項。第二項はhosei_C20_eq64=11.6d-12*now_TT_JulianYear)は
!> zero-tide。式(6.6)で計算される固体潮汐は永久潮汐が含まれている。
!> よって、表6.2のC20の値から永久潮汐を引いてから固体潮汐を足す必要がある。
!> その処理が(6.13),(6.14)。
subroutine sub_keisan_doutekihosei_CnmSnm(tt1,tt2,ut11,ut12,&
    &now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad, &
    & pos_Sun_ITRFTT_km, pos_Moon_ITRFTT_km, out_keisan_Cnm, out_keisan_Snm)
    use teisuu_EG, only : keisuu_Cnm_EGM2008, keisuu_Snm_EGM2008,C20_J2000_eq64,max_nm
    use calc_chouseki_kotai_kyoku, only : sub_calc_chouseki_kotaichikyuu, &
        & sub_calc_chouseki_kotaichikyuu_kaiyou_kyoku

    use sub_chouseki_kaiyou, only : calc_chouseki_kaiyou_beta6
    use mod_ocean_tide_class, only : buncho_zentai_jittai
    
!20261006修正。C20の動的補正で永久潮汐を二回計算していた間違いを修正。
!IERSconventions2010のp89,(6.13)あたり。
use teisuu_EG, only : Love_k2_anel

    real(8), intent(in) :: tt1,tt2,ut11,ut12
    real(8), intent(in) :: now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad
    real(8), intent(in) :: pos_Sun_ITRFTT_km(1:3), pos_Moon_ITRFTT_km(1:3)
    real(8), intent(out) ::  out_keisan_Cnm(2:max_nm,0:max_nm), out_keisan_Snm(2:max_nm,0:max_nm)



    !固体地球潮汐による動的な変化の配列。瞬間値を計算する。
    !(n,m)=(2,0),(2,1),(2,2),(3,0),(3,1),(3,2),(3,3),(4,0),(4,1),(4,2)だけを考える。
    !IERS Conventions (2010).pdfの82/179の式(6.6)とその次の式(6.7)を実装した。
    real(8) :: Delta_kotai_Cnm(2:4,0:3)
    real(8) :: Delta_kotai_Snm(2:4,0:3)

    !地球の変形に依る係数の変化分。式(6.4),(6.5)の実装。
    real(8) :: hosei_C20_eq64, hosei_C30_eq64, hosei_C40_eq64
    real(8) :: C21_Eq65,S21_Eq65


    !海洋潮汐の計算で使う。
    real(8) :: beta6(1:6)
    !海洋潮汐による重力係数の補正値。
    real(8) :: hosei_Cnm_kaiyou(2:100,0:100), hosei_Snm_kaiyou(2:100,0:100)

    ! !94/179の補正式。固体地球極、海洋極潮汐の補正はこの二つだけ。
    real(8) :: Delta_kyoku_C21, Delta_kyoku_S21


    !Cnm,Snmの動的補正で使う。
    integer :: int_n,int_m

!20261006の二重計算していた永久潮汐の修正。
real(8) :: Delta_C20_perm

       !ここで地球の変形と潮汐の影響を計算して、Cnm,Snmのリアルタイム値を更新する。
        !地球の変形は80/179の式(6.4)と81/179の式(6.5)を使う。

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↓地球の変形と潮汐によるCnm,Snmの変形。!!!!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


!80/179の式(6.4)に基づくC20,C30,C40の時間に依存する補正値。
hosei_C20_eq64=11.6d-12*now_TT_JulianYear
hosei_C30_eq64=4.9d-12*now_TT_JulianYear
hosei_C40_eq64=4.7d-12*now_TT_JulianYear

!81/179の式(6.5)に基づくC21,S21の値。補正値ではない。EGM2008の値の代わりにこれを使う。
!この値に摂動を足す。
C21_Eq65=sqrt(3.0d0)*heikin_xp_rad*C20_J2000_eq64&
&-heikin_xp_rad*keisuu_Cnm_EGM2008(2,2)+heikin_yp_rad*keisuu_Snm_EGM2008(2,2)
S21_Eq65=-sqrt(3.0d0)*heikin_yp_rad*C20_J2000_eq64&
&-heikin_yp_rad*keisuu_Cnm_EGM2008(2,2)-heikin_xp_rad*keisuu_Snm_EGM2008(2,2)

       ! write(*,*) "!"


        ! write(*,*) "Sun dist check:", norm2(pos_Sun_ITRFTT_km)
        ! write(*,*) "Moon dist check:", norm2(pos_Moon_ITRFTT_km)

!固体地球潮汐での補正値Delta_kotai_Cnm, Delta_kotai_Snmの計算。
!ここでは、太陽と月の座標をITRFTTで使うので、変換して渡す。
!オリジナルではICRFTDBspで計算したものをR_mat_GCRFTCG_to_ITRFTTで変換していた。
!R_mat_GCRFTCG_to_ITRFTTは渡さなくてよくなった。
call sub_calc_chouseki_kotaichikyuu(&
        &pos_Sun_ITRFTT_km, pos_Moon_ITRFTT_km, &
        &Delta_kotai_Cnm, Delta_kotai_Snm)


!↓20261006修正。
! zero-tideのC20を使うので、補正値から永久潮汐成分を除く。
! IERS Conventions (2010), 式(6.13), (6.14)。
Delta_C20_perm = 4.4228d-8 * (-0.31460d0) &
                * real(Love_k2_anel(0), kind=8)

Delta_kotai_Cnm(2,0) = Delta_kotai_Cnm(2,0) - Delta_C20_perm
!↑20261006修正。


!write(*,*) "!!"

!ここで、海洋潮汐の計算を行う。
!beta6は瞬間値であり、ここで計算する。
call calc_chouseki_kaiyou_beta6(tt1,tt2,ut11,ut12,beta6)
call buncho_zentai_jittai%keisan_CnmSnm_doutekihosei(beta6, hosei_Cnm_kaiyou, hosei_Snm_kaiyou)

! 固体地球極、海洋極の潮汐。
! xp,ypの瞬間値とその瞬間の平均値を引数にしているので、時間自体は引数にしてない。
call sub_calc_chouseki_kotaichikyuu_kaiyou_kyoku(&
        &val_m1_rad,val_m2_rad,Delta_kyoku_C21,Delta_kyoku_S21)


!動的補正を足して、重力の計算に渡す。
!ひとまず初期化。
out_keisan_Cnm=0.0d0
out_keisan_Snm=0.0d0





!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↓動的補正を足していく。!!!!!!!!!!

!まずは海洋潮汐。
!hosei_Cnm_kaiyou(int_n,int_m)のnは100以下である。EGM2008の係数の読み込みはmax_nm次までなので、
!そのうち小さいほうまでを計算する。
!n=2は元になる値(潮汐を考えない値)が違うので、別に処理する。そのため次のループはn>=3で。

!↓20261006修正。
!元の書き方はこれ。
! loop_int_n: do int_n=3,min(100,max_nm)
!     loop_int_m: do int_m=0,int_n
!     out_keisan_Cnm(int_n,int_m)=keisuu_Cnm_EGM2008(int_n,int_m)+hosei_Cnm_kaiyou(int_n,int_m)
!     out_keisan_Snm(int_n,int_m)=keisuu_Snm_EGM2008(int_n,int_m)+hosei_Snm_kaiyou(int_n,int_m)
!     end do loop_int_m
! end do loop_int_n
!上の書き方だと、101次以上の係数が海洋潮汐と関係なく消える。ただ、hosei_Cnm_kaiyouの次数が100以下なので、
!EGM2008の係数のコピーと海洋潮汐の計算は別々にする。
loop_int_n: do int_n=3,max_nm
    loop_int_m: do int_m=0,int_n
    out_keisan_Cnm(int_n,int_m)=keisuu_Cnm_EGM2008(int_n,int_m)
    out_keisan_Snm(int_n,int_m)=keisuu_Snm_EGM2008(int_n,int_m)
    end do loop_int_m
end do loop_int_n


loop_int_n2: do int_n=3,min(100,max_nm)
    loop_int_m2: do int_m=0,int_n
    out_keisan_Cnm(int_n,int_m)=out_keisan_Cnm(int_n,int_m)+hosei_Cnm_kaiyou(int_n,int_m)
    out_keisan_Snm(int_n,int_m)=out_keisan_Snm(int_n,int_m)+hosei_Snm_kaiyou(int_n,int_m)
    end do loop_int_m2
end do loop_int_n2
!↑20261006修正。



!n=2の分は別に行う。(6.4),(6.5)でC20,C21,S21の基準値がEGM2008とは違うため。
out_keisan_Cnm(2,0)=C20_J2000_eq64+hosei_Cnm_kaiyou(2,0)
out_keisan_Snm(2,0)=hosei_Snm_kaiyou(2,0)
out_keisan_Cnm(2,1)=C21_Eq65+hosei_Cnm_kaiyou(2,1)
out_keisan_Snm(2,1)=S21_Eq65+hosei_Snm_kaiyou(2,1)
out_keisan_Cnm(2,2)=keisuu_Cnm_EGM2008(2,2)+hosei_Cnm_kaiyou(2,2)
out_keisan_Snm(2,2)=keisuu_Snm_EGM2008(2,2)+hosei_Snm_kaiyou(2,2)

!式(6.4)の補正分を足す。
!20261006修正。max_nmが2,3のときに問題が起こらないように。
out_keisan_Cnm(2,0)=out_keisan_Cnm(2,0)+hosei_C20_eq64
if (max_nm >= 3) then
out_keisan_Cnm(3,0)=out_keisan_Cnm(3,0)+hosei_C30_eq64
end if
if (max_nm >= 4) then
out_keisan_Cnm(4,0)=out_keisan_Cnm(4,0)+hosei_C40_eq64
end if

!固体潮汐を足す。
!Delta_kotai_Cnmは(n,m)=(2,0),(2,1),(2,2),(3,0),(3,1),(3,2),(3,3),(4,0),(4,1),(4,2)のみ。
do int_n = 2, min(4,max_nm)!もとは4だったけど、20261006に修正した。
do int_m = 0, 2
    out_keisan_Cnm(int_n,int_m)=out_keisan_Cnm(int_n,int_m)+Delta_kotai_Cnm(int_n,int_m)
    out_keisan_Snm(int_n,int_m)=out_keisan_Snm(int_n,int_m)+Delta_kotai_Snm(int_n,int_m)
end do
end do
!n=3,m=3だけは別に。
!20261006修正。max_nmの値。
if (max_nm >= 3) then
    out_keisan_Cnm(3,3)=out_keisan_Cnm(3,3)+Delta_kotai_Cnm(3,3)
    out_keisan_Snm(3,3)=out_keisan_Snm(3,3)+Delta_kotai_Snm(3,3)
end if

!極潮汐。これは(n,m)=(2,1)のみ。
out_keisan_Cnm(2,1)=out_keisan_Cnm(2,1)+Delta_kyoku_C21
out_keisan_Snm(2,1)=out_keisan_Snm(2,1)+Delta_kyoku_S21


!↑動的補正を足していく。!!!!!!!!!!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↑地球の変形と潮汐によるCnm,Snmの変形。!!!!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!    



end subroutine sub_keisan_doutekihosei_CnmSnm

!> 動的補正を考えないときのサブルーチン。このときはEGM2008の値をそのまま使う。
subroutine dummy_sub_keisan_doutekihosei_CnmSnm(tt1,tt2,ut11,ut12,&
    &now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad, &
    & pos_Sun_ITRFTT_km, pos_Moon_ITRFTT_km, out_keisan_Cnm, out_keisan_Snm)
    use teisuu_EG, only : keisuu_Cnm_EGM2008, keisuu_Snm_EGM2008,max_nm

    
    real(8), intent(in) :: tt1,tt2,ut11,ut12
    real(8), intent(in) :: now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad
    real(8), intent(in) :: pos_Sun_ITRFTT_km(1:3), pos_Moon_ITRFTT_km(1:3)
    real(8), intent(out) ::  out_keisan_Cnm(2:max_nm,0:max_nm), out_keisan_Snm(2:max_nm,0:max_nm)

    integer :: int_n,int_m

    do int_n = 2, max_nm
        do int_m = 0, int_n
            out_keisan_Cnm(int_n,int_m)=keisuu_Cnm_EGM2008(int_n,int_m)
            out_keisan_Snm(int_n,int_m)=keisuu_Snm_EGM2008(int_n,int_m)            
        end do        
    end do

end subroutine dummy_sub_keisan_doutekihosei_CnmSnm


end module keisan_doutekihosei_CnmSnm