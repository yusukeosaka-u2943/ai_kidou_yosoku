# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/kidou_earthgravity/sub_kantan.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/kidou_earthgravity/sub_kantan.f90"
!> 簡単な関数をまとめておく。今あるのは、
!> クロネッカーδ:Kr_delta(int_n,int_m)。
!> 出力のKr_deltaは実数型。
!> 三次元の外積gaiseki。入出力は実数。
!> sin theta,cos thetaからthetaの値を求める関数。
!> 備忘録だけど、moduleでimplicit noneしてれば、その中の関数やサブルーチンで
!> 再度宣言する必要なし。
module mod_kantan_func
  implicit none
contains


!> クロネッカーδ。整数int_n,int_mに対して等しいとき1、違うとき0を返す。
!> 返す値は実数。
pure function Kr_delta(int_n,int_m) result(res)
    integer,intent(in) :: int_n,int_m
    real(8) :: res !resultにはintent(out)明示不可。

    !定義ここまで。
    
    if(int_n==int_m)then
            res=1.0d0
        else
            res=0.0d0
    end if

end function Kr_delta

!内積は組み込みのdot_productを使う(fortran90で実装された組み込み関数)。
! !> 内積の関数。mklにもあるんだけどこっちの方が使い勝手良い。。
! !> 組み込み関数dot_productを使うべき。そっちは次元の制限がないのと
! !> 計算アルゴリズムが優れているので。
! function naiseki(vec1,vec2) result(retval)
!  real(8), intent(in) :: vec1(1:3), vec2(1:3)
!  real(8) :: retval

! retval=vec1(1)*vec2(1)+vec1(2)*vec2(2)+vec1(3)*vec2(3)
  
! end function naiseki

!> 外積のサブルーチン。
!> 外部の変数を全く使わないので、simple属性をつける。これをつけるとコンパイルが
!> 最速になる。→simpleはコンパイルエラーになる。
pure subroutine gaiseki(vec1, vec2, vec3)
    real(8), intent(in) :: vec1(1:3),vec2(1:3)
    real(8), intent(out) :: vec3(1:3)

    vec3(1)=vec1(2)*vec2(3)-vec1(3)*vec2(2)
    vec3(2)=vec1(3)*vec2(1)-vec1(1)*vec2(3)
    vec3(3)=vec1(1)*vec2(2)-vec1(2)*vec2(1)

    
end subroutine gaiseki

!> sin theta,cos thetaの値が分かっているとき、
!> thetaの値を[0,2pi)で与える関数。
!> 実際には第一引数はsinの符号である。第二引数はcosの値。
pure function theta_sin_cos(sign_sin,val_cos) result(retval)
    use teisuu_EG, only : pi    
real(8), intent(in) :: sign_sin,val_cos
    real(8) :: retval

    real(8) :: temp_theta

    temp_theta=acos(hosei_pm1(val_cos))

    if ( sign_sin>=0.0d0 ) then
        retval=temp_theta
        else
        retval=2.0d0*pi-temp_theta
    end if
  
end function theta_sin_cos


!> ある値xが、本当は[-1,1]に入っているはずだけど、計算誤差ではみ出している可能性があるとき、
!> [-1,1]の範囲に補正する。acosなどで使う。
pure function hosei_pm1(val_x) result(out_val)
    real(8), intent(in) :: val_x
    real(8) :: out_val

    out_val=max(-1.0d0, min(1.0d0,val_x))
    
end function hosei_pm1



end module mod_kantan_func
