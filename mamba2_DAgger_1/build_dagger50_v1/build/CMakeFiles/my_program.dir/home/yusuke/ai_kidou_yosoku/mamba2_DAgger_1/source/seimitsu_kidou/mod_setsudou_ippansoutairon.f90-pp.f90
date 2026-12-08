# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_setsudou_ippansoutairon.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_setsudou_ippansoutairon.f90"
module hosei_ippansoutairon
    implicit none
    
    !teisuu_EGに移動。
    ! !(10.12)の式に出てくるパラメーター。
    ! !ポストニュートン力学パラメーター。一般相対論なら1。
    ! real(8),parameter :: PPN_beta=1.0d0
    ! real(8),parameter :: PPN_gamma=1.0d0
    ! !地球の角運動量の大きさ。空間はGCRFだろうけど、時間軸は不明。
    ! !ただ、この値自体が精度が低く、またこれが寄与する項の加速度も小さいので、
    ! !時間軸のスケール変換は意味がない。
    ! real(8),parameter :: ookisa_J_km2s=980.0d0


    ! !光速度
    ! real(8),parameter :: c_speedoflight_kms=299792.458d0

    
!ポインターを定義するための入出力だけを定めた抽象的なサブルーチンを
!格納しておく抽象インターフェース。
abstract interface
    subroutine ippansoutairon_interface(in_rv_GCRFTCG,&
    &in_vec_jiten_jiku_houkou_GCRFTCG,in_state_Sun_ICRF3TDBsp,kasokudo_kms2_GCRFTCG)

    real(8), intent(in) :: in_rv_GCRFTCG(1:6)
    real(8), intent(in) :: in_vec_jiten_jiku_houkou_GCRFTCG(1:3)
    real(8),intent(in) :: in_state_Sun_ICRF3TDBsp(1:6)
    real(8), intent(out) ::  kasokudo_kms2_GCRFTCG(1:3)
    end subroutine ippansoutairon_interface
end interface

! 相対論用の関数ポインター。メインプログラムでセットするからsaveは不要なんだけど(プログラム終了まで残るので)、精神衛生上つけとく。
procedure(ippansoutairon_interface), pointer,save :: pointer_ippansoutairon_force => null()
!メインプログラムで一般相対論の補正を使うときは
!pointer_ippansoutairon_force=>ippansoutairon_kasokudo_kms2_GCRFTCG
!とし、一般相対論の補正を使わないときは
!pointer_ippansoutairon_force=>dummy_ippansoutairon_kasokudo_kms2_GCRFTCG
!とする。
!力を計算するときは
!call pointer_ippansoutairon_force(in_TDBsp_sec,in_rv_GCRFTCG,kasokudo_kms2_GCRFTCG)
!とする。

contains

!> 155/179の(10.12)を全部実装する。個別にonoffを管理するかは後で考える。
!> 太陽の位置の計算は重力の計算のところで行ったが、ここは個別に再度行う。
!> 重力の方はジェネリックなサブルーチンにしてしまったので、太陽の時だけ
!> 例外処理を作るのとここでもう一回計算するのどっちが早いかよく分からんし。
!> in_TDBsp_secは引数として渡さなくていい。ここでは太陽の位置計算しないので。
subroutine ippansoutairon_kasokudo_kms2_GCRFTCG(in_rv_GCRFTCG,&
    &in_vec_jiten_jiku_houkou_GCRFTCG,in_state_Sun_ICRF3TDBsp,kasokudo_kms2_GCRFTCG)
    use teisuu_Stars, only : gm_Sun_GCRFTCG_km3s2
    !use spice_interfaces!spicelib.libの関数の型をinterfaceで定義。コンパイル時の型チェックのため。
    !use mod_sofa!地球のGMの値、GCRFTCG系。
    use mod_kantan_func,only : gaiseki!外積の計算で。
    use teisuu_EG, only : para_mu_km3s2_GCRFTCG,para_LG,PPN_beta,PPN_gamma,ookisa_J_km2s,c_speedoflight_kms

    real(8), intent(in) :: in_rv_GCRFTCG(1:6)
    real(8), intent(in) :: in_vec_jiten_jiku_houkou_GCRFTCG(1:3)
    real(8),intent(in) :: in_state_Sun_ICRF3TDBsp(1:6)
    real(8), intent(out) ::  kasokudo_kms2_GCRFTCG(1:3)



    !太陽から見た地球の位置と速度。
    real(8) :: basho_EtoS_GCRFTCG(1:3),sokudo_EtoS_GCRFTCG(1:3),kyori_Eto_S
    
    !人工衛星の位置と速度。
    real(8) :: basho_sat_GCRFTCG(1:3),sokudo_sat_GCRFTCG(1:3),kyori_sat_GCRFTCG

    !地球(単位質量当り)の角運動量ベクトル。空間はGCRFだけど時間軸不明。
    real(8) :: vec_J(1:3)

    !加速度を計算するときの内積と外積の値。
    real(8) :: sokudo2jou,naiseki_rv,vec_gaiseki_rv(1:3),naiseki_rJ,vec_gaiseki_vJ(1:3)
    real(8) :: vec_gaiseki_RdotR(1:3),vec_gaiseki_RdotRv(1:3)

! !太陽の位置と速度を再度計算。ICRF3TDBspなのでGCRFTCGに変換する。
! call SPKEZR(str_Sun, in_TDBsp_sec, 'J2000', 'NONE', 'EARTH', state_Sun_ICRF3TDBsp, lt)
!ICRF3とGCRFは軸の向きは同じなので、スケール変換だけでいい。
!TDBspは平均的にはTTと同じ。
!(10.12)では、地球の、太陽に対する位置速度なので、太陽を原点とするために逆の符号にする。
!EtoS→Earth to Sun。
basho_EtoS_GCRFTCG(1:3)=-in_state_Sun_ICRF3TDBsp(1:3)/(1.0d0-para_LG)
sokudo_EtoS_GCRFTCG(1:3)=-in_state_Sun_ICRF3TDBsp(4:6)
kyori_Eto_S=norm2(basho_EtoS_GCRFTCG)

!人工衛星の速度と場所のベクトルを切り出しておく。
basho_sat_GCRFTCG(1:3)=in_rv_GCRFTCG(1:3)
sokudo_sat_GCRFTCG(1:3)=in_rv_GCRFTCG(4:6)
kyori_sat_GCRFTCG=norm2(basho_sat_GCRFTCG)

!地球の自転軸の方向ベクトル。vec_jiten_jiku_houkou_GCRFTCG(1:3)。
vec_J=ookisa_J_km2s*in_vec_jiten_jiku_houkou_GCRFTCG

!地球の、太陽に対する座標であることに注意。
!あとはJ,beta,gammaの値を与えて、GMの値を持ってくる。GCRFTCGで。
!para_mu_km3s2_GCRFTCGが地球のGM。mod_sofaにある。
!gm_Sun_GCRFTCG_km3s2が太陽のGM。


sokudo2jou=dot_product(sokudo_sat_GCRFTCG,sokudo_sat_GCRFTCG)
naiseki_rv=dot_product(basho_sat_GCRFTCG,sokudo_sat_GCRFTCG)
call gaiseki(basho_sat_GCRFTCG,sokudo_sat_GCRFTCG, vec_gaiseki_rv)
naiseki_rJ=dot_product(basho_sat_GCRFTCG,vec_J)
call gaiseki(sokudo_sat_GCRFTCG,vec_J, vec_gaiseki_vJ)


call gaiseki(sokudo_EtoS_GCRFTCG,basho_EtoS_GCRFTCG,vec_gaiseki_RdotR)
call gaiseki(vec_gaiseki_RdotR,sokudo_sat_GCRFTCG,vec_gaiseki_RdotRv)

!1,2項目はGM/(c^2r^3)でくくる。
!155/179の(10.12)を実装する。
kasokudo_kms2_GCRFTCG=&
&(para_mu_km3s2_GCRFTCG/c_speedoflight_kms**2/kyori_sat_GCRFTCG**3)*&
&(&
    !第一項。
        &(2.0d0*(PPN_beta+PPN_gamma)*para_mu_km3s2_GCRFTCG/kyori_sat_GCRFTCG&
        &-PPN_gamma*sokudo2jou)*basho_sat_GCRFTCG&
        &+2.0d0*(1.0d0+PPN_gamma)*naiseki_rv*sokudo_sat_GCRFTCG&
    !第二項。ベクトルを割ると、成分のかずだけ割り算が実行される。あらかじめ割ったスカラーに、後からベクトルを掛ける方が早い。
    !スカラーの部分を括弧にすることで、処理の順番を強制。
        &+(1.0d0+PPN_gamma)*((3.0d0*naiseki_rJ/kyori_sat_GCRFTCG**2)*vec_gaiseki_rv&
        &+vec_gaiseki_vJ)&
&)&
!第三項。
&-(1.0d0+2.0d0*PPN_gamma)*(gm_Sun_GCRFTCG_km3s2/c_speedoflight_kms**2/kyori_Eto_S**3)&
&*vec_gaiseki_RdotRv


end subroutine ippansoutairon_kasokudo_kms2_GCRFTCG


!これは相対論効果を使わないときに、ポインターで指定するダミー関数。
subroutine dummy_ippansoutairon_kasokudo_kms2_GCRFTCG(in_rv_GCRFTCG,&
    &in_vec_jiten_jiku_houkou_GCRFTCG,in_state_Sun_ICRF3TDBsp,kasokudo_kms2_GCRFTCG)

    real(8), intent(in) :: in_rv_GCRFTCG(1:6)
    real(8), intent(in) :: in_vec_jiten_jiku_houkou_GCRFTCG(1:3)
    real(8),intent(in) :: in_state_Sun_ICRF3TDBsp(1:6)
    real(8), intent(out) ::  kasokudo_kms2_GCRFTCG(1:3)

    kasokudo_kms2_GCRFTCG=0.0d0
    
end subroutine dummy_ippansoutairon_kasokudo_kms2_GCRFTCG

!> 入力論理変数がTなら一般相対論を使い、Fなら使わない。
!> 関数ポインターへの代入をこっちに持ってきた。
!> useでなるべくonly属性をつけ、かつ少ないものを参照するようにするため。
!> 関数ポインターが呼び出しうるサブルーチンをこのようにかいておくことで、doxygenの
!> 解析で止まらずに構造がつかめる。
!> @calls ippansoutairon_kasokudo_kms2_GCRFTCG
!> @calls dummy_ippansoutairon_kasokudo_kms2_GCRFTCG
!>
subroutine kettei_onoff_ippansoutairon(in_logical)
    logical, intent(in) :: in_logical

if(in_logical)then
        pointer_ippansoutairon_force=>ippansoutairon_kasokudo_kms2_GCRFTCG
    else
        !一般相対論の補正を使わないときは0を返すダミー関数を指定する。
        pointer_ippansoutairon_force=>dummy_ippansoutairon_kasokudo_kms2_GCRFTCG
end if
    
end subroutine kettei_onoff_ippansoutairon


end module hosei_ippansoutairon
