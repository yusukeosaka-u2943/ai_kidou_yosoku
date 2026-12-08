!> 削除したmod_henkan_rv_kp6.f90を復活させて、名前を変えた。git restoreについては別のtxtファイル参照。
!> 慣性系のR,Vからケプ6を計算するサブルーチン。それ以外は不要。
!> r,vの配列の順番は、x,y,z,vx,vy,vzで、
!> ケプ6の配列の順番はa,e,i,Omega,omega,thetaである。
module henkan_rv_kp6
    use teisuu_EG
    use mod_kantan_func,only : gaiseki
    implicit none
    
contains

!ちなみにだけどscr_Eの計算で使うmu間違ってた。
! !> 慣性系のvec_R,vec_Vからkp6=(a,e,i,LOmega,omega,theta)を求める。
! !> 自作のサブルーチンだったけど、spiceを使ったほうが確実(特にe=0で)なので、これは使わない。
! subroutine kansei_to_kp6_jisaku(vec_rv,out_kp6)

!     real(8), intent(in) :: vec_rv(1:6)
!     real(8), intent(out) :: out_kp6(1:6)


!     real(8) :: vec_r(1:3),vec_v(1:3)
!     real(8) :: temp_a_km,temp_e,temp_i_rad,temp_LOmega_rad,temp_omega_rad,temp_theta_rad

!     !e,LOmegaの計算で引数の範囲の逸脱を防ぐための変数。
!     real(8) :: temp_e_sq,hikisuu_LOmega

!     real(8) :: r0,scr_E,vec_AM(1:3),scr_L
!     real(8) :: vec_i_ell(1:3)


!     !vec_rの単位ベクトル。
!     real(8) :: hat_vec_r(1:3)

!     real(8) :: temp_LOmega_bar,temp_omega_bar,temp_theta_bar

!     real(8) :: vec_O1(1:3),vec_O2(1:3)
!     real(8) :: sin_theta_p_omega,cos_theta_p_omega
!     real(8) :: sin_theta,cos_theta,sin_omega,cos_omega

!     !sin_thetaの符号。
!     real(8) :: sign_sin_theta

!     !sin theta,cos omegaの符号を得るための変数。
!     real(8) :: temp_sin_theta,temp_cos_omega


!     vec_r(1:3)=vec_rv(1:3)
!     vec_v(1:3)=vec_rv(4:6)


!     !r0=sqrt(naiseki(vec_r,vec_r))
!     r0=norm2(vec_r)
    
!     !vec_rの単位ベクトルを用意。後で内積を計算するため。
!     hat_vec_r=vec_r/r0

!     !エネルギー\mathscr{E}。
!     !scr_E=naiseki(vec_v,vec_v)/2.0d0-para_mu_km3s2_ITRFTT/r0
!     scr_E=dot_product(vec_v,vec_v)/2.0d0-para_mu_km3s2_EGM2008_ITRFTT/r0

!     !角運動量ベクトル。
!     call gaiseki(vec_r,vec_v,vec_AM)


!     !角運動量の大きさ\mathscr{L}。
!     !scr_L=sqrt(naiseki(vec_AM,vec_AM))
!     scr_L=norm2(vec_AM)

!     !角運動量方向の単位ベクトルi_{\ell}=O_3。
!     vec_i_ell=vec_AM/scr_L

!     !a(km)。
!     temp_a_km=-para_mu_km3s2_EGM2008_ITRFTT/(2.0d0*scr_E)

!     !e^2のはずだけど、右辺の形は数値誤差で負になり得る。
!     temp_e_sq=1.0d0+2.0d0*scr_E*scr_L**2/para_mu_km3s2_EGM2008_ITRFTT**2

!     !eの平方根の中身が負の時、その大きさが10^-9よりも大きければ
!     !それはエラーと見なして止める。
!     if(temp_e_sq<-1.0d-9)then
!         write(*,*) "error e^2<0"
!         write(*,*) "e^2=",temp_e_sq
!         stop
!     end if
!     !そうでなければ計算誤差でわずかに負になっただけとみなし、
!     !0に補正する。
!     if(temp_e_sq<0.0d0)then
!     temp_e_sq=0.0d0
!     end if

!     !eはこれ。
!     temp_e=sqrt(temp_e_sq)


!     !i
!     temp_i_rad=acos(vec_i_ell(3))


!     !もしsin i=0ならLOmega=0でよい。
!     if(sin(temp_i_rad)==0.0d0)then
!        temp_LOmega_rad=0.0d0

!     else
!         !acos(-vec_i_ell(2)/sin(temp_i))の引数がpm1の外にあるかもしれない。
!         !逸脱の幅が10^-9より大きければエラーとみなしてとめる。
!         !10^-9以内であれば計算誤差によるものとして補正する。
!         hikisuu_LOmega=-vec_i_ell(2)/sin(temp_i_rad)

!         !↓↓↓↓↓↓↓↓↓↓↓
!         if(hikisuu_LOmega>=1.0d0)then

!             !逸脱が大きすぎれば止める。
!             if(hikisuu_LOmega>1.0d0+10.0d0**(-9))then
!                 write(*,*) "error hikisuu_LOmega large"
!                 write(*,*) "hikisuu_LOmega=",hikisuu_LOmega
!                 stop
!             end if

!             !止めない場合はhikisuu_LOmega=1に補正するが、
!             !これからLOmega=0が得られる。
!             temp_LOmega_rad=0.0d0
!             !↑↑↑↑↑↑↑↑↑↑↑

!             !↓↓↓↓↓↓↓↓↓↓↓
!         else if(hikisuu_LOmega<=-1.0d0)then

!             !逸脱が大きすぎれば止める。
!             if(hikisuu_LOmega<-1.0d0-10.0d0**(-9))then
!                 write(*,*) "error hikisuu_LOmega small"
!                 write(*,*) "hikisuu_LOmega=",hikisuu_LOmega
!                 stop
!             end if

!             !止めない場合はhikisuu_LOmega=-1に補正するが、
!             !これからLOmega=piが得られる。
!             temp_LOmega_rad=pi
!             !↑↑↑↑↑↑↑↑↑↑↑

!             !次のelseのとき、-1<hikisuu_LOmega<1である。
!         else

!             temp_LOmega_bar=acos(hikisuu_LOmega)
!                 if(vec_i_ell(1)>=0.0d0)then
!                     temp_LOmega_rad=temp_LOmega_bar
!                     else
!                     temp_LOmega_rad=2.0d0*pi-temp_LOmega_bar
!                 end if

!         end if!if(hikisuu_LOmega>=1.0d0)thenの分。

!     end if!if(sin(temp_i)==0.0d0)thenの分。


!     !↓↓↓↓↓↓↓↓↓↓↓↓↓↓
!     !theta,omegaの計算。

!     vec_O1(1)=cos(temp_LOmega_rad)
!     vec_O1(2)=sin(temp_LOmega_rad)
!     vec_O1(3)=0.0d0

!     vec_O2(1)=-sin(temp_LOmega_rad)*cos(temp_i_rad)
!     vec_O2(2)=cos(temp_LOmega_rad)*cos(temp_i_rad)
!     vec_O2(3)=sin(temp_i_rad)

!     !まずe=0ならomegaは定義されないので0として差し支えない。
!     if(temp_e==0.0d0)then
!         temp_omega_rad=0.0d0

!         !e=0ならr0=aのはずなんだけど、誤差のせいかr0/=aになることがある。
!         !そのため、cos thetaを/aで与えると大きさが1を超えることがある。
!         !そもそもvec_rの単位ベクトルを使えばよい。
!         !cos_theta=naiseki(hat_vec_r,vec_O1)
!         cos_theta=dot_product(hat_vec_r,vec_O1)
        
!         !cos_thetaが大きすぎたら止める。
!         if(abs(cos_theta)>1.0d0+10.0d0**(-9))then
!             write(*,*) "error cos_theta=", cos_theta
!             write(*,*) "r0=",r0
!             write(*,*) "temp_a=",temp_a_km
!             stop
!         end if
!         !止まらなければ逸脱はそれほど大きくない。
!         !pm1に再調整する。
!         if(cos_theta>1.0d0)then
!             cos_theta=1.0d0
!             else if(cos_theta<-1.0d0)then
!             cos_theta=-1.0d0
!         end if

!         !sin_theta自体は不要。
!         !sin_theta=sign(1.0d0,naiseki(hat_vec_r,vec_O2))*sqrt(1.0d0-cos_theta**2)
!         !sin_thetaの符号が分かれば十分。
!         !sign_sin_theta=sign(1.0d0,naiseki(hat_vec_r,vec_O2))
!         sign_sin_theta=sign(1.0d0,dot_product(hat_vec_r,vec_O2))

!         temp_theta_bar=acos(cos_theta)
!         if(sign_sin_theta>=0.0d0)then
!         temp_theta_rad=temp_theta_bar
!         else
!         temp_theta_rad=2.0d0*pi-temp_theta_bar
!         end if

!         !次は、eが0でない場合。
!     else!if(temp_e==0.0d0)thenの分岐。


!         !theta+omegaのcos,sin。
!         !cos_theta_p_omega=naiseki(hat_vec_r,vec_O1)
!         !sin_theta_p_omega=naiseki(hat_vec_r,vec_O2)
!         !上のように別々に求めると、数値的にS^2+C^2=1が担保されない。
!         !そこで、片方だけ計算してもう片方は符号から得る。
!         !sin_theta_p_omega=naiseki(hat_vec_r,vec_O2)
!         sin_theta_p_omega=dot_product(hat_vec_r,vec_O2)

!         !大きすぎたら止める。
!         if(abs(sin_theta_p_omega)>1.0d0+10.0d0**(-9))then
!         write(*,*) "error sin_theta_p_omega=", sin_theta_p_omega
!         stop
!         end if
!         !大きすぎなければpm1に再調整する。
!         if(sin_theta_p_omega>1.0d0)then
!         sin_theta_p_omega=1.0d0
!         else if(sin_theta_p_omega<-1.0d0)then
!         sin_theta_p_omega=-1.0d0
!         end if



!         !cos_theta_p_omega=sign(1.0d0,naiseki(hat_vec_r,vec_O1))*&
!         cos_theta_p_omega=sign(1.0d0,dot_product(hat_vec_r,vec_O1))*&
!         &sqrt(1.0d0-sin_theta_p_omega**2)

!         !cos theta。
!         cos_theta=(temp_a_km*(1.0d0-temp_e**2)/r0-1.0d0)/temp_e

!         !cos_thetaの大きさが1を超えていたら計算でNaNが出る。
!         !大きすぎたら止める。
!         if(abs(cos_theta)>1.0d0+10.0d0**(-9))then
!         write(*,*) "error cos_theta=", cos_theta
!         stop
!         end if
!         !大きすぎなければpm1に再調整する。
!         if(cos_theta>1.0d0)then
!             cos_theta=1.0d0
!             else if(cos_theta<-1.0d0)then
!             cos_theta=-1.0d0
!         end if


!         !sin omega,cos omega
!         sin_omega=-(&
!         &sqrt(temp_a_km*(1.0d0-temp_e**2)/para_mu_km3s2_EGM2008_ITRFTT)*&
!         !&naiseki(vec_v,vec_O1)+sin_theta_p_omega&
!         &dot_product(vec_v,vec_O1)+sin_theta_p_omega&
!         &)/temp_e

!         !大きさが1を超えていたら計算でNaNが出る。
!         !大きすぎたら止める。
!         if(abs(sin_omega)>1.0d0+10.0d0**(-9))then
!             write(*,*) "error sin_omega=", sin_omega
!             stop
!         end if
!         !さほどでもなければ数値誤差とみなして再調整する。
!         if(sin_omega>1.0d0)then
!             sin_omega=1.0d0
!             else if(sin_omega<-1.0d0)then
!             sin_omega=-1.0d0
!         end if

!         !この右辺がcos_omegaそのものなんだけど、S^2+C^2=1を
!         !保証するために、符号だけ取ってその大きさはsqrt(1-S^2)で定める。
!         temp_cos_omega=(&
!         &sqrt(temp_a_km*(1.0d0-temp_e**2)/para_mu_km3s2_EGM2008_ITRFTT)*&
!         !&naiseki(vec_v,vec_O2)-cos_theta_p_omega&
!         &dot_product(vec_v,vec_O2)-cos_theta_p_omega&
!         &)/temp_e

!         cos_omega=sign(1.0d0,temp_cos_omega)*&
!         &sqrt(1.0d0-sin_omega**2)

!         if(cos_omega/=0.0d0)then
!             temp_sin_theta=(sin_theta_p_omega-cos_theta*sin_omega)/cos_omega
!             else
!             temp_sin_theta=-cos_theta_p_omega/sin_omega
!         end if

!         !sing(a,b)はbの符号をaの絶対値に掛けた値を返す。
!         !a=1.0d0なら、bの符号を返す。注意としてb=0.0d0でも1.0d0になる。
!         sin_theta=sign(1.0d0,temp_sin_theta)*&
!         &sqrt(1.0d0-cos_theta**2)


!         !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!         !↓temp_omega,temp_thetaはここで。
!         temp_omega_bar=acos(cos_omega)
!         if(sin_omega>=0.0d0)then
!             temp_omega_rad=temp_omega_bar
!             else
!             temp_omega_rad=2.0d0*pi-temp_omega_bar
!         end if

!         temp_theta_bar=acos(cos_theta)
!         if(sin_theta>=0.0d0)then
!             temp_theta_rad=temp_theta_bar
!             else
!             temp_theta_rad=2.0d0*pi-temp_theta_bar
!         end if
!         !↑temp_omega,temp_thetaはここで。
!         !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!     end if!if(temp_e==0.0d0)thenの分。
!     !theta,omegaの計算。
!     !↑↑↑↑↑↑↑↑↑↑↑↑↑↑



!     out_kp6(1)=temp_a_km
!     out_kp6(2)=temp_e
!     out_kp6(3)=temp_i_rad
!     out_kp6(4)=temp_LOmega_rad
!     out_kp6(5)=temp_omega_rad
!     out_kp6(6)=temp_theta_rad

! end subroutine kansei_to_kp6_jisaku

subroutine kansei_to_kp6(vec_rv, out_kp6)
    use spice_interfaces, only : oscelt
    real(8), intent(in) :: vec_rv(1:6)
    real(8), intent(out) :: out_kp6(1:6)

    real(8) :: temp_elts(1:8)

    call oscelt(vec_rv,0.0d0,para_mu_km3s2_GCRFTCG,temp_elts)
    

    !↓は確認してない。
out_Kp6(2) = temp_elts(2)  ! e (離心率)
out_Kp6(3) = temp_elts(3)  ! i (軌道傾斜角)
out_Kp6(4) = temp_elts(4)  ! Omega (昇交点赤経)
out_Kp6(5) = temp_elts(5)  ! omega (近地点引数)
out_Kp6(6) = temp_elts(6)  ! M0 (平均近点角)

! --- 【超重要】近点距離 (RP) から 軌道長半径 (a) への逆変換 ---
! SPICEの elts(1) は近点距離 q = a(1-e) なので、a = q / (1-e) で復元します。
if (out_Kp6(2) /= 1.0d0) then
    out_Kp6(1) = temp_elts(1) / (1.0d0 - out_Kp6(2))
else
    out_Kp6(1) = 0.0d0  ! 放物線軌道の場合は a は定義されない（または無限大）ため安全弁
end if


end subroutine kansei_to_kp6


end module henkan_rv_kp6