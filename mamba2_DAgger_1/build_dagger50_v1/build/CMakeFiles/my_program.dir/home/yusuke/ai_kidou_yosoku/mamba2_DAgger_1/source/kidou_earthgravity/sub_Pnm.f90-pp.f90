# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/kidou_earthgravity/sub_Pnm.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/kidou_earthgravity/sub_Pnm.f90"
!> 規格化したPnmと微分値を計算するサブルーチン。
!> 与えられたn次までの全ての項を計算する。
module mod_Pnm_nm_dake
  use teisuu_EG
  implicit none

contains

!> Pnmとその微分を計算するサブルーチンの本体。
!> 第一引数n=int_nとして、n'<=nおよび0<=m<=n'にたいして、
!> 第二引数x=val_xに対するPn'mおよびその微分値を配列で返す。
!> n'をとめてmを0からn'まで変えるのではなく、mごとにn'=mからn'=nまで計算する。
  subroutine calc_Pnm(int_n,val_x,sub_val_Pnm,sub_val_Pnm_bibun)
    implicit none

    real(8),intent(in) :: val_x
    
    integer(8),intent(in) :: int_n
    real(8),intent(out) :: sub_val_Pnm(0:int_n,0:int_n)
    real(8),intent(out) :: sub_val_Pnm_bibun(0:int_n,0:int_n)
    
    integer(8) :: int_ndash,int_m,int_k
    real(8) :: val_m
    real(8) :: inv_ndash !1/nのこと。
    real(8) :: kaijou_sqrt
    real(8) :: keisuu1,keisuu2 !漸化式で使う係数。

    !定義ここまで。
    
    !出力するPnmの配列の定義。source以降は初期値(fortran2003以降)。
    !allocate(sub_val_Pnm(0:int_n,0:int_n), source=0.0d0)
    !allocate(sub_val_Pnm_bibun(0:int_n,0:int_n), source=0.0d0)

    !まずはm=0から
    sub_val_Pnm(0,0)=1.0d0
    sub_val_Pnm(1,0)=sqrt(3.0d0)*val_x

    !微分値。
    sub_val_Pnm_bibun(0,0)=0.0d0
    sub_val_Pnm_bibun(1,0)=sqrt(3.0d0)

        do int_ndash=2,int_n
          !1/nの変数を与えておく。
          inv_ndash=1.0d0/dble(int_ndash)

          keisuu1=sqrt((2.0d0+inv_ndash)*(2.0d0-inv_ndash))

          keisuu2=(1.0d0-inv_ndash)*sqrt((2.0d0+inv_ndash)/(2.0d0-3.0d0*inv_ndash))

          sub_val_Pnm(int_ndash,0)=keisuu1*val_x*sub_val_Pnm(int_ndash-1,0)&
          &-keisuu2*sub_val_Pnm(int_ndash-2,0)

          !微分値はn-1でのPnmを使うことに注意。
          sub_val_Pnm_bibun(int_ndash,0)=keisuu1*&
          &(sub_val_Pnm(int_ndash-1,0)+val_x*sub_val_Pnm_bibun(int_ndash-1,0))&
          &-keisuu2*sub_val_Pnm_bibun(int_ndash-2,0)
        end do
    
  
    !m>=1に対して。
    do int_m=1,int_n-2
      val_m=dble(int_m)

      kaijou_sqrt=1.0d0
      do int_k=1,int_m
        kaijou_sqrt=kaijou_sqrt*sqrt(1.0d0-1.0d0/(2.0d0*dble(int_k)))*sqrt(1.0d0-val_x**2)
      end do

      !n=m,m+1での値。
      sub_val_Pnm(int_m,int_m)=sqrt(2.0d0*(2.0d0*val_m+1.0d0))*kaijou_sqrt
      sub_val_Pnm(int_m+1,int_m)=sqrt(2.0d0*(2.0d0*val_m+3.0d0)*(2.0d0*val_m+1.0d0))*val_x*kaijou_sqrt

      !n=m,m+1での微分値。
      sub_val_Pnm_bibun(int_m,int_m)=-val_m*sqrt(2.0d0*(2.0d0*val_m+1.0d0))*val_x*kaijou_sqrt/(1.0d0-val_x**2)
      sub_val_Pnm_bibun(int_m+1,int_m)=sqrt(2.0d0*(2.0d0*val_m+3.0d0)*(2.0d0*val_m+1.0d0))*&
      &(1.0d0-(1.0d0+val_m)*val_x**2)*kaijou_sqrt/(1.0d0-val_x**2)

      do int_ndash=int_m+2,int_n
        inv_ndash=1.0d0/dble(int_ndash)

        keisuu1=sqrt((2.0d0+inv_ndash)*(2.0d0-inv_ndash)/&
        &(1.0d0+val_m*inv_ndash)/(1.0d0-val_m*inv_ndash))

        keisuu2=sqrt((2.0d0+inv_ndash)*(1.0d0+(val_m-1.0d0)*inv_ndash)&
        &*(1.0d0-(val_m+1.0d0)*inv_ndash)/(2.0d0-3.0d0*inv_ndash)&
        &/(1.0d0+val_m*inv_ndash)/(1.0d0-val_m*inv_ndash))

        sub_val_Pnm(int_ndash,int_m)=keisuu1*val_x*sub_val_Pnm(int_ndash-1,int_m)&
        &-keisuu2*sub_val_Pnm(int_ndash-2,int_m)

        sub_val_Pnm_bibun(int_ndash,int_m)=keisuu1*&
        &(val_x*sub_val_Pnm_bibun(int_ndash-1,int_m)+sub_val_Pnm(int_ndash-1,int_m))&
        &-keisuu2*sub_val_Pnm_bibun(int_ndash-2,int_m)

      end do

    end do

    !m=n-1に対して。
      int_m=int_n-1
      val_m=dble(int_m)

      kaijou_sqrt=1.0d0
        do int_k=1,int_m
          kaijou_sqrt=kaijou_sqrt*sqrt(1.0d0-1.0d0/(2.0d0*dble(int_k)))*sqrt(1.0d0-val_x**2)
        end do

      sub_val_Pnm(int_m,int_m)=sqrt(2.0d0*(2.0d0*val_m+1.0d0))*kaijou_sqrt
      sub_val_Pnm(int_m+1,int_m)=sqrt(2.0d0*(2.0d0*val_m+3.0d0)*(2.0d0*val_m+1.0d0))*val_x*kaijou_sqrt

      sub_val_Pnm_bibun(int_m,int_m)=-val_m*sqrt(2.0d0*(2.0d0*val_m+1.0d0))*val_x*kaijou_sqrt/(1.0d0-val_x**2)
      sub_val_Pnm_bibun(int_m+1,int_m)=sqrt(2.0d0*(2.0d0*val_m+3.0d0)*(2.0d0*val_m+1.0d0))*&
      &(1.0d0-(1.0d0+val_m)*val_x**2)*kaijou_sqrt/(1.0d0-val_x**2)


    !m=nに対して。
      int_m=int_n
      val_m=dble(int_m)

      kaijou_sqrt=1.0d0
        do int_k=1,int_m
          kaijou_sqrt=kaijou_sqrt*sqrt(1.0d0-1.0d0/(2.0d0*dble(int_k)))*sqrt(1.0d0-val_x**2)
        end do
      
      sub_val_Pnm(int_m,int_m)=sqrt(2.0d0*(2.0d0*val_m+1.0d0))*kaijou_sqrt
      sub_val_Pnm_bibun(int_m,int_m)=-val_m*sqrt(2.0d0*(2.0d0*val_m+1.0d0))*val_x*kaijou_sqrt/(1.0d0-val_x**2)
      

    
  end subroutine calc_Pnm
end module mod_Pnm_nm_dake
