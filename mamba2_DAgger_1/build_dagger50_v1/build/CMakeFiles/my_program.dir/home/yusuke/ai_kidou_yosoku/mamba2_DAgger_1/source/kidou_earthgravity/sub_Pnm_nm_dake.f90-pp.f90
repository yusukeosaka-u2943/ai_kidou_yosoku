# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/kidou_earthgravity/sub_Pnm_nm_dake.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/kidou_earthgravity/sub_Pnm_nm_dake.f90"
!> sub_Pnm_nm_dake.f90を切り取り。
!> 引数xでの値として、指定されたn,mに対する規格化したPnmの値だけを返す。
!> 与えられたn次までの全ての項を計算する。
module mod_Pnm_tokutei_nm_dake
  use teisuu_EG
  implicit none

contains

!> 規格化されたPnmを計算するサブルーチンの本体。
!> 第一引数n=int_n、第二引数m=int_mに対して、
!> 第三引数x=val_xに対するPnmの値を返す。
!> n>=mなので、n'=mからn'を増やしてn'=nでの値を求める。
  subroutine calc_Pnm_tokutei_nm_dake(int_n,int_m,val_x,out_val_Pnm)
    implicit none
    integer,intent(in) :: int_n,int_m
    real(8),intent(in) :: val_x
    
    real(8),intent(out) :: out_val_Pnm

    !最後のnmだけ返すので、途中は一時的な配列として漸化式を計算する。
    !この引数はn'で、n'はmから始まってnまでである。out_val_Pnm=hairetsu_zenka(n)である。
    real(8) :: hairetsu_zenka(0:int_n)

    integer(8) :: int_ndash,int_k
    real(8) :: val_m
    real(8) :: inv_ndash !1/nのこと。
    real(8) :: kaijou_sqrt
    real(8) :: keisuu1,keisuu2 !漸化式で使う係数。

    !定義ここまで。
    
    !出力するPnmの配列の定義。source以降は初期値(fortran2003以降)。
    !allocate(sub_val_Pnm(0:int_n,0:int_n), source=0.0d0)
    !allocate(sub_val_Pnm_bibun(0:int_n,0:int_n), source=0.0d0)

    !こいつらはselectの外でいいはず。
val_m=dble(int_m)
kaijou_sqrt=1.0d0



!まずはm=0から
value_m: if (int_m==0) then 
    hairetsu_zenka(0)=1.0d0
    hairetsu_zenka(1)=sqrt(3.0d0)*val_x


        do int_ndash=2,int_n
          !1/nの変数を与えておく。
          inv_ndash=1.0d0/dble(int_ndash)

          keisuu1=sqrt((2.0d0+inv_ndash)*(2.0d0-inv_ndash))

          keisuu2=(1.0d0-inv_ndash)*sqrt((2.0d0+inv_ndash)/(2.0d0-3.0d0*inv_ndash))

         hairetsu_zenka(int_ndash)=keisuu1*val_x*hairetsu_zenka(int_ndash-1)&
          &-keisuu2*hairetsu_zenka(int_ndash-2)

        end do
    
!1<=m<=n-2に対して。
else if (int_m>=1 .and.  int_m<=int_n-2) then  
      

      do int_k=1,int_m
        kaijou_sqrt=kaijou_sqrt*sqrt(1.0d0-1.0d0/(2.0d0*dble(int_k)))*sqrt(1.0d0-val_x**2)
      end do

      !n=m,m+1での値。
      hairetsu_zenka(int_m)=sqrt(2.0d0*(2.0d0*val_m+1.0d0))*kaijou_sqrt
      hairetsu_zenka(int_m+1)=sqrt(2.0d0*(2.0d0*val_m+3.0d0)*(2.0d0*val_m+1.0d0))*val_x*kaijou_sqrt

      do int_ndash=int_m+2,int_n
        inv_ndash=1.0d0/dble(int_ndash)

        keisuu1=sqrt((2.0d0+inv_ndash)*(2.0d0-inv_ndash)/&
        &(1.0d0+val_m*inv_ndash)/(1.0d0-val_m*inv_ndash))

        keisuu2=sqrt((2.0d0+inv_ndash)*(1.0d0+(val_m-1.0d0)*inv_ndash)&
        &*(1.0d0-(val_m+1.0d0)*inv_ndash)/(2.0d0-3.0d0*inv_ndash)&
        &/(1.0d0+val_m*inv_ndash)/(1.0d0-val_m*inv_ndash))

        hairetsu_zenka(int_ndash)=keisuu1*val_x*hairetsu_zenka(int_ndash-1)&
        &-keisuu2*hairetsu_zenka(int_ndash-2)

      end do

!m=n-1に対して。    
else if(int_m==int_n-1) then 

        do int_k=1,int_m
          kaijou_sqrt=kaijou_sqrt*sqrt(1.0d0-1.0d0/(2.0d0*dble(int_k)))*sqrt(1.0d0-val_x**2)
        end do

      !hairetsu_zenka(int_m,int_m)=sqrt(2.0d0*(2.0d0*val_m+1.0d0))*kaijou_sqrt
      hairetsu_zenka(int_m+1)=sqrt(2.0d0*(2.0d0*val_m+3.0d0)*(2.0d0*val_m+1.0d0))*val_x*kaijou_sqrt


!m=nに対して。
else if (int_m==int_n) then       

        do int_k=1,int_m
          kaijou_sqrt=kaijou_sqrt*sqrt(1.0d0-1.0d0/(2.0d0*dble(int_k)))*sqrt(1.0d0-val_x**2)
        end do
      
      hairetsu_zenka(int_m)=sqrt(2.0d0*(2.0d0*val_m+1.0d0))*kaijou_sqrt
else
  write(*,*) "error int_n,int_m=", int_n,int_m
  error stop
end if value_m
 
      
    
!出力。
out_val_Pnm=hairetsu_zenka(int_n)

  end subroutine calc_Pnm_tokutei_nm_dake


end module mod_Pnm_tokutei_nm_dake
