!> mod_sub_force.f90の名前を変えて保存。統合プログラムで使うのはこっち。
!> サブルーチンvector_forceの名前が漠然としていてよくないので。
module mod_force_EG
    !use teisuu_EG←これを消してもコンパイルできたので消した。
    implicit none
    

!alpha,betaは2:max_nm,0:max_nm-2。
!gammaは2:max_nm、deltaは1:max_nm-1。
!epsilonは2:max_nm,0:max_nm-1。    
real(8), save,protected, allocatable :: alpha_nm(:,:),beta_nm(:,:)
real(8), save,protected, allocatable :: gamma_m(:),delta_m(:)
real(8), save,protected, allocatable :: epsilon_nm(:,:)

contains

!> 動的補正により時間に依存するCnm,Snmを引数に持つことにした。
!> 地心座標系で、位置xyz(in_vec)における地球の重力out_vecの計算。
!> もともとはvector_forceというサブルーチンだったけど、重力だけを計算するように変更。
!> max_calc_nは重力高次項のnとして考える値の最大値。
!> max_calc_n=1はケプラー運動。
!> 地球重力はこのサブルーチンで計算。高次項はforce_gra_nmを呼び出す。
!> このサブルーチンでは高次項だけを計算することに変更。主要項はJ2000系で計算する。
!> というのもJ2000とitrfでの座標変換による微小誤差の影響を排除するため。
subroutine force_EG_ITRF_TT(max_calc_n,in_vec_r,keisan_Cnm,keisan_Snm,out_vec)
integer(8), intent(in) :: max_calc_n
real(8), intent(in) :: in_vec_r(1:3)
real(8), intent(in) :: keisan_Cnm(2:,0:),keisan_Snm(2:,0:)
real(8), intent(out) :: out_vec(1:3)

!位置の極座標表示。
real(8) :: dis_r,theta,varphi

! !Unyoroに起因する力、-∇Unyoro。
! real(8) :: force_r(1:3)


!xyzを極座標にする。重力主要項だけでもrは必要なので。
call henkan_xyz_to_rthetaphi(in_vec_r,dis_r,theta,varphi)


!ここで呼び出す関数が、Unyoro(高次項のポテンシャル)の寄与。
if(max_calc_n==1)then
    out_vec=0.0d0
    else if(max_calc_n>=2)then
    !xyzを極座標にする。
    !call henkan_xyz_to_rthetaphi(in_vec,dis_r,theta,varphi)
    !ここでCnm,Snmを渡して重力高次項を計算する。
    call force_gra_nm(dis_r,theta,varphi,max_calc_n,keisan_Cnm,keisan_Snm,out_vec)
    else 
    write(*,*) "error VECTOR_FORCE max_calc_n=", max_calc_n
    error stop
end if

! !主要項はここでは計算しない。force_rという変数も消していいかも。
! !out_vec=-(para_mu/dis_r**3)*in_vec+force_r
! out_vec=force_r

end subroutine force_EG_ITRF_TT

!> Pines法を採用して地球重力の高次項を計算する。直角座標を球座標に変換しない。
!> この方法だと球座標での特異点が発生しない。
!> max_nmはteisuu_EGから持ってくればいいから引数にする必要なし。
subroutine force_EG_ITRFTT_pines(in_vec_r,keisan_Cnm,keisan_Snm,out_vec)
    use teisuu_EG, only : max_nm, &
    &hankei_sekidou_a_earth_km_EGM2008_ITRFTT,para_mu_km3s2_EGM2008_ITRFTT
    real(8), intent(in) :: in_vec_r(1:3)
    real(8), intent(in) :: keisan_Cnm(2:,0:),keisan_Snm(2:,0:)
    real(8), intent(out) :: out_vec(1:3)


    real(8) :: dis_r,vec_p(1:3)
    real(8) :: Lambda(1:3,1:3)

    !-1開始なのは微分での表示対策。
    real(8) :: Real_R(-1:max_nm),Imag_I(-1:max_nm)
    
    integer :: int_n,int_m,int_j

    !LP_Aは漸化式を使うのでn=0,1も必要。微分では必要ない。
    real(8) :: LP_A(0:max_nm,0:max_nm),LP_Anm_bibun(2:max_nm,0:max_nm)
    real(8) :: keisuu_R(2:max_nm,0:max_nm,1:3), keisuu_I(2:max_nm,0:max_nm,1:3)


    !加速度の内mu/r^2を除いたもの。
    real(8) :: temp_force(1:3)

    real(8) :: ratio_ar

    !r=sqrt(x^2+y^2+z^2)
    dis_r=norm2(in_vec_r)
    !規格化。
    vec_p(1:3)=in_vec_r(1:3)/dis_r

!Lambda_{ij}=r\partial p_i/\partial x_j
Lambda(1,1)=1.0d0-vec_p(1)**2
Lambda(1,2)=-vec_p(1)*vec_p(2)
Lambda(1,3)=-vec_p(1)*vec_p(3)
Lambda(2,1)=-vec_p(1)*vec_p(2)
Lambda(2,2)=1.0d0-vec_p(2)**2
Lambda(2,3)=-vec_p(2)*vec_p(3)
Lambda(3,1)=-vec_p(1)*vec_p(3)
Lambda(3,2)=-vec_p(2)*vec_p(3)
Lambda(3,3)=1.0d0-vec_p(3)**2


!方位角に関するR,Iの値を与える。
!引数の-1は微分のときのm-1、m=0の対策。式を煩雑にしないため。
Real_R(-1)=0.0d0
Imag_I(-1)=0.0d0

Real_R(0)=1.0d0
Imag_I(0)=0.0d0
do int_m = 1, max_nm
    Real_R(int_m)=vec_p(1)*Real_R(int_m-1)-vec_p(2)*Imag_I(int_m-1)
    Imag_I(int_m)=vec_p(1)*Imag_I(int_m-1)+vec_p(2)*Real_R(int_m-1)
end do

!LPはルジャンドルとパインズの名前から。
!一応初期化。
LP_A=0.0d0
!まずは対角項。
LP_A(0,0)=1.0d0
LP_A(1,1)=sqrt(3.0d0)
do int_m = 2, max_nm
    LP_A(int_m,int_m)=gamma_m(int_m)*LP_A(int_m-1,int_m-1)
end do


LP_A(1,0)=sqrt(3.0d0)*vec_p(3)
do int_m = 1, max_nm-1
    LP_A(int_m+1,int_m)=delta_m(int_m)*vec_p(3)*LP_A(int_m,int_m)
end do

!n>=m+2の項。
do int_m = 0, max_nm
    do int_n = int_m+2, max_nm
        LP_A(int_n,int_m)=alpha_nm(int_n,int_m)*vec_p(3)*LP_A(int_n-1,int_m)&
        &-beta_nm(int_n,int_m)*LP_A(int_n-2,int_m)
    end do    
end do

!Anmの微分を与える。
LP_Anm_bibun=0.0d0!一応初期化。
do int_n = 2, max_nm
    do int_m = 0, int_n-1
        LP_Anm_bibun(int_n,int_m)=epsilon_nm(int_n,int_m)*LP_A(int_n,int_m+1)
    end do    
end do

do int_n = 2, max_nm
    LP_Anm_bibun(int_n,int_n)=0.0d0
end do

do int_n = 2, max_nm
    do int_m = 0, int_n
        do int_j = 1, 3
            keisuu_R(int_n,int_m,int_j)=&
            &-dble(int_n+1)*vec_p(int_j)*Real_R(int_m)*LP_A(int_n,int_m)&
            &+dble(int_m)*(Lambda(1,int_j)*Real_R(int_m-1)-Lambda(2,int_j)*Imag_I(int_m-1))&
            &*LP_A(int_n,int_m)+Real_R(int_m)*Lambda(3,int_j)*LP_Anm_bibun(int_n,int_m)

            keisuu_I(int_n,int_m,int_j)=&
            &-dble(int_n+1)*vec_p(int_j)*Imag_I(int_m)*LP_A(int_n,int_m)&
            &+dble(int_m)*(Lambda(1,int_j)*Imag_I(int_m-1)+Lambda(2,int_j)*Real_R(int_m-1))&
            &*LP_A(int_n,int_m)+Imag_I(int_m)*Lambda(3,int_j)*LP_Anm_bibun(int_n,int_m)
        end do
    end do    
end do

!n,mの寄与を足していく。mu/r^2は除外してある。
temp_force=0.0d0
do int_n = 2, max_nm
    ratio_ar=(hankei_sekidou_a_earth_km_EGM2008_ITRFTT/dis_r)**int_n
    do int_m = 0, int_n
        do int_j = 1, 3
           temp_force(int_j)=temp_force(int_j)+ratio_ar*(&
           &keisan_Cnm(int_n,int_m)*keisuu_R(int_n,int_m,int_j)&
           &+keisan_Snm(int_n,int_m)*keisuu_I(int_n,int_m,int_j)&
           &)
        end do
    end do
end do

!mu/r^2を掛けて、ITRFTTでの加速度として出力する。
out_vec(1:3)=para_mu_km3s2_EGM2008_ITRFTT/dis_r**2*temp_force(1:3)

end subroutine force_EG_ITRFTT_pines

!> Anmに関する漸化式で使う係数を計算しておく。プログラムの最初に一回だけ実行する。
subroutine keisan_hairetsu_nm()
    use teisuu_EG, only : max_nm
use mod_kantan_func, only : Kr_delta
    integer :: int_n,int_m
    real(8) :: val_n,val_m

allocate(alpha_nm(2:max_nm,0:max_nm-2))
allocate(beta_nm(2:max_nm,0:max_nm-2)) 
allocate(gamma_m(2:max_nm))
allocate(delta_m(1:max_nm-1))
allocate(epsilon_nm(2:max_nm,0:max_nm-1))
alpha_nm=0.0d0
beta_nm=0.0d0
gamma_m=0.0d0
delta_m=0.0d0
epsilon_nm=0.0d0

do int_n = 2, max_nm
    val_n=dble(int_n)
    do int_m = 0, int_n-2
        val_m=dble(int_m)
        alpha_nm(int_n,int_m)=sqrt((2.0d0*val_n+1.0d0)*(2.0d0*val_n-1.0d0)&
        &/(val_n+val_m)/(val_n-val_m))
        beta_nm(int_n,int_m)=sqrt((2.0d0*val_n+1.0d0)*(val_n+val_m-1.0d0)*(val_n-val_m-1.0d0)&
        &/(val_n+val_m)/(val_n-val_m)/(2.0d0*val_n-3.0d0))
    end do   
end do

do int_m = 2, max_nm
    gamma_m(int_m)=sqrt(1.0d0+1.0d0/(2.0d0*dble(int_m)))    
end do

do int_m = 1, max_nm-1
    delta_m(int_m)=sqrt(2.0d0*dble(int_m)+3.0d0)    
end do


do int_n = 2, max_nm
    val_n=dble(int_n)
    do int_m = 0, int_n-1
        val_m=dble(int_m)
        epsilon_nm(int_n,int_m)=sqrt((val_n-val_m)*(val_n+val_m+1.0d0)&
        &*(2.0d0-Kr_delta(int_m,0))/2.0d0)
    end do
end do


end subroutine keisan_hairetsu_nm


!> 力の内、重力高次項の-∇Unyoroの値。r,theta,varphiでの値。
!> n=max_calc_n>=2次まで計算する。
subroutine force_gra_nm(dis_r,theta,varphi,max_calc_n,keisan_Cnm,keisan_Snm,force_r)
!use teisuuモジュールで定義。
use mod_Pnm_nm_dake
real(8), intent(in) :: dis_r,theta,varphi
integer(8), intent(in) :: max_calc_n
real(8), intent(in) :: keisan_Cnm(2:,0:),keisan_Snm(2:,0:)
real(8), intent(out) :: force_r(1:3)

!計算速度を上げるため。
real(8) :: sintheta
!m varphiのsin,cos。配列にした。引数はint_m。
real(8) :: cos_mphi(0:max_calc_n),sin_mphi(0:max_calc_n)

!Unyoroのr,theta,varphiでの偏微分での級数。
real(8) :: temp_dUnyoro_dr,temp_dUnyoro_dtheta,temp_dUnyoro_dvarphi
!a_E/rのn乗。
real(8) :: ratio_ar


!Unyoroのr,theta,varphiでの偏微分。
real(8) :: dUnyoro_dr,dUnyoro_dtheta,dUnyoro_dvarphi



!極座標のxyzでの微分。theta,varphiの微分は無次元化。
real(8) :: dr_dx,dr_dy,dr_dz,rdtheta_dx,rdtheta_dy,&
&rdtheta_dz,rdvarphi_dx,rdvarphi_dy,rdvarphi_dz


integer :: int_n,int_m
!real(8) :: val_n,val_m

!ルジャンドル関数の引数xi。
real(8) :: xi
!xiでのルジャンドル関数の値と微分値。teisuu_EGに定義を移動した。
!REAL(8), ALLOCATABLE :: val_Pnm(:,:),val_Pnm_bibun(:,:)
    !ルジャンドル関数はここでしか使わないので、定義をここにした。
    real(8) :: val_Pnm(0:max_calc_n,0:max_calc_n)
    real(8) :: val_Pnm_bibun(0:max_calc_n,0:max_calc_n)


!ルジャンドル関数の引数をxiで表しておく。
xi=cos(theta)

!計算速度を上げるため。
sintheta=sin(theta)

!重い処理をnごとに繰り返さない。
do int_m=0,max_calc_n
    cos_mphi(int_m) = cos(dble(int_m)*varphi)
    sin_mphi(int_m) = sin(dble(int_m)*varphi)
end do

!--------------------------------------------!
!↓Unyoroのr,theta,varphiでの偏微分での級数。!
temp_dUnyoro_dr=0.0d0
temp_dUnyoro_dtheta=0.0d0
temp_dUnyoro_dvarphi=0.0d0




call calc_Pnm(max_calc_n,xi,val_Pnm,val_Pnm_bibun)

do int_n=2,max_calc_n
    ratio_ar=(hankei_sekidou_a_earth_km_EGM2008_ITRFTT/dis_r)**int_n


!keisan_Cnm,keisan_Snmが動的補正を受けた重力係数。
    do int_m=0,int_n
        ! cos_mphi=cos(dble(int_m)*varphi)
        ! sin_mphi=sin(dble(int_m)*varphi)

        temp_dUnyoro_dr=temp_dUnyoro_dr+ratio_ar&
        &*( keisan_Cnm(int_n,int_m)*cos_mphi(int_m)+keisan_Snm(int_n,int_m)*sin_mphi(int_m) )&
        &*val_Pnm(int_n,int_m)*dble(int_n+1)

        temp_dUnyoro_dtheta=temp_dUnyoro_dtheta+ratio_ar&
        &*( keisan_Cnm(int_n,int_m)*cos_mphi(int_m)+keisan_Snm(int_n,int_m)*sin_mphi(int_m) )&
        &*val_Pnm_bibun(int_n,int_m)*sintheta

        temp_dUnyoro_dvarphi=temp_dUnyoro_dvarphi+ratio_ar&
        &*(keisan_Cnm(int_n,int_m)*sin_mphi(int_m)-keisan_Snm(int_n,int_m)*cos_mphi(int_m) )&
        &*val_Pnm(int_n,int_m)*dble(int_m)

    end do!int_mの分。
end do!int_nの分。
!↑Unyoroのr,theta,varphiでの偏微分での級数。!
!--------------------------------------------!


!Unyoroのr,theta,varphiでの偏微分。
dUnyoro_dr=para_mu_km3s2_EGM2008_ITRFTT/dis_r**2*temp_dUnyoro_dr
dUnyoro_dtheta=para_mu_km3s2_EGM2008_ITRFTT/dis_r**2*temp_dUnyoro_dtheta
dUnyoro_dvarphi=para_mu_km3s2_EGM2008_ITRFTT/dis_r**2*temp_dUnyoro_dvarphi


!極座標のxyzでの微分。theta,varphiのxyz微分はrを掛けて無次元化。
!よって入力引数にrは不要で、theta,varphiだけでいい。
call xyz_rthetavarphi_bibun(theta,varphi,&
&dr_dx,dr_dy,dr_dz,rdtheta_dx,rdtheta_dy,&
&rdtheta_dz,rdvarphi_dx,rdvarphi_dy,rdvarphi_dz)




force_r(1)=-dr_dx*dUnyoro_dr-rdtheta_dx*dUnyoro_dtheta-rdvarphi_dx*dUnyoro_dvarphi
force_r(2)=-dr_dy*dUnyoro_dr-rdtheta_dy*dUnyoro_dtheta-rdvarphi_dy*dUnyoro_dvarphi
force_r(3)=-dr_dz*dUnyoro_dr-rdtheta_dz*dUnyoro_dtheta-rdvarphi_dz*dUnyoro_dvarphi



end subroutine force_gra_nm


!> 地球固定系のxyzから極座標への変換。
pure subroutine henkan_xyz_to_rthetaphi(val_vec_r,dis_r,theta,varphi)
!use teisuuモジュールで定義。
use mod_kantan_func, only : theta_sin_cos
implicit none

real(8), intent(in) :: val_vec_r(1:3)
real(8), intent(out) :: dis_r,theta,varphi

real(8) :: val_x,val_y,val_z
real(8) :: C_theta
real(8) :: C_varphi,sign_S_varphi,alpha
val_x=val_vec_r(1)
val_y=val_vec_r(2)
val_z=val_vec_r(3)

!dis_r=sqrt(val_x**2+val_y**2+val_z**2)
dis_r=norm2(val_vec_r)

!0<=theta<=piなので、sin thetaの値は不要。
C_theta=val_z/dis_r

theta=acos(C_theta)


!varphiの計算方法を改良した。確実にNaNが出ないように。
if ( abs(val_x)>=abs(val_y) ) then
        alpha=abs(val_y)/abs(val_x)
        C_varphi=sign(1.0d0,val_x)/sqrt(1.0d0+alpha**2)
    else
        alpha=abs(val_x)/abs(val_y)
        C_varphi=sign(1.0d0,val_x)*alpha/sqrt(1.0d0+alpha**2)  
end if

!sin_varphiの符号はいずれにしてもyの符号である。
sign_S_varphi=sign(1.0d0,val_y)

varphi=theta_sin_cos(sign_S_varphi,C_varphi)


end subroutine henkan_xyz_to_rthetaphi


!> 極座標のxyzでの微分。rの微分dr/dxなどはそのままであるが、
!> theta,varphiの微分はrを掛けて無次元化した量を返す。
!> そのため、入力の引数はtheta,varphiだけでよく、rは不要。
!> 当初のプログラムでは引数として使っていたが、20260116に削除した。
!> 説明不足。
subroutine xyz_rthetavarphi_bibun(theta,varphi,&
&dr_dx,dr_dy,dr_dz,rdtheta_dx,rdtheta_dy,&
&rdtheta_dz,rdvarphi_dx,rdvarphi_dy,rdvarphi_dz)

implicit none

real(8), intent(in) :: theta,varphi
real(8), intent(out) :: dr_dx,dr_dy,dr_dz,&
&rdtheta_dx,rdtheta_dy,rdtheta_dz,&
&rdvarphi_dx,rdvarphi_dy,rdvarphi_dz

real(8) :: C_th,S_th,C_phi,S_phi

C_th=cos(theta)
S_th=sin(theta)
C_phi=cos(varphi)
S_phi=sin(varphi)

dr_dx=S_th*C_phi
dr_dy=S_th*S_phi
dr_dz=C_th

rdtheta_dx=C_th*C_phi
rdtheta_dy=C_th*S_phi
rdtheta_dz=-S_th

!NaNの原因を探るための場合分け。
if ( abs(S_th)<1.0d-9 ) then
    write(*,*) "small S_th=",S_th
    error stop    
end if

rdvarphi_dx=-S_phi/S_th
rdvarphi_dy=C_phi/S_th
rdvarphi_dz=0.0d0

end subroutine xyz_rthetavarphi_bibun


end module mod_force_EG