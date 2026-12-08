# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/henkan_kp6_to_rv.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/henkan_kp6_to_rv.f90"
!> sub_SunMoonGravity.f90のStarsGravity_calcにあったini_kp6_to_rv_GCRF_TCGを独立させた。
!> なぜあの場所にあったのか今となっては意味不明なので。
module henkan_kp6_to_rv
    implicit none
    
contains


!> GCRFTCG系のケプラー要素を入力とし、同じくGCRFTCGでの位置と速度に変換。
!> StarsGravity_calcから移動してきた。
!> ケプラー要素をそのまま初期値として与えるもの。誤差を考慮しない。
subroutine ini_kp6_to_rv_GCRF_TCG_gosa0(Kp6, initial_StateVector)
    use spice_interfaces, only : conics
    use teisuu_EG, only : para_mu_km3s2_GCRFTCG

    !入力のケプラー要素。普段使っているのと違うので注意。
    real(8), intent(in) :: Kp6(1:6)
    !Kp6(1)=a長半径(km)
    !Kp6(2)=e離心率
    !Kp6(3)=i軌道傾斜角(rad)
    !Kp6(4)=Omega昇交点赤経(rad)
    !Kp6(5)=omega近地点引数(rad)
    !Kp6(6)=M0計算開始時刻(utc)での平均近点角(rad)


    !real(8),intent(out) :: tcg1_day_temp, tcg2_day_temp !UTCを変換したTCG時間。単位「日」。
    !tcg1は変換ソフトに応じて.0または.5で終る実数。tcg2は0以上1未満。
    
    !設定した初期時刻でのJ2000座標系での初期位置と速度。単位はkm,km/s。
    real(8), intent(out) ::  initial_StateVector(1:6)


    
    real(8) :: elts(1:8)
    ! elts(1)近点距離Perifocal distance ($r_p$)$km$
    ! elts(2)離心率Eccentricity ($e$)なし
    ! elts(3)軌道傾斜角Inclination ($i$)ラジアン
    ! elts(4)昇交点赤経Longitude of ascending node ($\Omega$)ラジアン
    ! elts(5)近点引数Argument of periapsis ($\omega$)ラジアン
    ! elts(6)平均近点離角Mean anomaly at epoch ($M_0$)ラジアン
    ! elts(7)元期（エポック）Epoch of elements ($T_0$)TDB（秒）基準にする時間。M0を定義する時間、と言ってもいい。
    ! 今は、初期条件での位置と速度を出すだけなので0.0d0を代入すればよい。
    ! elts(8)重力定数Gravitational parameter ($\mu$)$km^3/s^2$。今はegm2008準拠でWGS84の値を使う。

    !地球近傍での軌道計算はTDBでは行わない。
    ! ! 2. UTCをエフェメリス時間EphemerisTime(TDB)に変換
    ! !この処理は少し重いので、初期時刻での一回だけこれを実行し、以降は
    ! !etに実数としてΔtを足す。
    ! call STR2ET(sub_utc, EpTime)

    !utc='2026-01-28T12:00:00:000000000'をTCGに変換する。整数部分tcg1と小数部分tcgに分ける。
    !統合、で行うことにする。
    !call henkan_utc_to_tcg(sub_utc, tcg1_day_temp, tcg2_day_temp)

    elts(1)=Kp6(1)*(1.0d0-Kp6(2))
    elts(2)=Kp6(2)
    elts(3)=Kp6(3)
    elts(4)=Kp6(4)
    elts(5)=Kp6(5)
    elts(6)=Kp6(6)
    elts(7)=0.0d0!いまはelts(6)の値での位置と速度を知りたいだけなので、elts(6)を定義する時刻elts(7)、
    !およびconicsの第二引数(経過時間)は両方とも0.0d0にしておく。

    !ITRFTTでの値を代入してはならない。GCRF-TCG系での変換をしているので。
    !elts(8)=para_mu_km3s2_ITRFTT !WGS84の地球のGMを代入する。この値は変わらないのでサブルーチンで代入するか悩ましい。
    elts(8)=para_mu_km3s2_GCRFTCG

     !出力はkm,km/s。xyz軸はGCRFの方向。
    !conicsはspiceのサブルーチンだけど、このサブルーチンは座標系の変換をしない。
    !そのため、どの座標系の値としてeltsを定義しているかで決まる。
    call conics(elts, 0.0d0, initial_StateVector)    

end subroutine ini_kp6_to_rv_GCRF_TCG_gosa0


!> GCRFTCG系のケプラー要素を入力とし、同じくGCRFTCGでの位置と速度に変換。
!> ケプラー要素に指定した誤差を追加する。
subroutine ini_kp6_to_rv_GCRF_TCG_gosa_ari(Kp6, initial_StateVector)
    use spice_interfaces, only : conics
    use teisuu_EG, only : para_mu_km3s2_GCRFTCG,&
    &gosa_pos_cm_dir_R_doukei,gosa_pos_cm_dir_T_alongtrack,gosa_pos_cm_dir_N_AM,&
    &gosa_vel_cms_dir_R_doukei,gosa_vel_cms_dir_T_alongtrack,gosa_vel_cms_dir_N_AM

    use mod_kantan_func, only : gaiseki

    !入力のケプラー要素。普段使っているのと違うので注意。
    real(8), intent(in) :: Kp6(1:6)
    !Kp6(1)=a長半径(km)
    !Kp6(2)=e離心率
    !Kp6(3)=i軌道傾斜角(rad)
    !Kp6(4)=Omega昇交点赤経(rad)
    !Kp6(5)=omega近地点引数(rad)
    !Kp6(6)=M0計算開始時刻(utc)での平均近点角(rad)


    !real(8),intent(out) :: tcg1_day_temp, tcg2_day_temp !UTCを変換したTCG時間。単位「日」。
    !tcg1は変換ソフトに応じて.0または.5で終る実数。tcg2は0以上1未満。
    
    !設定した初期時刻でのJ2000座標系での初期位置と速度。単位はkm,km/s。
    real(8), intent(out) ::  initial_StateVector(1:6)

    real(8) :: elts(1:8)
    ! elts(1)近点距離Perifocal distance ($r_p$)$km$
    ! elts(2)離心率Eccentricity ($e$)なし
    ! elts(3)軌道傾斜角Inclination ($i$)ラジアン
    ! elts(4)昇交点赤経Longitude of ascending node ($\Omega$)ラジアン
    ! elts(5)近点引数Argument of periapsis ($\omega$)ラジアン
    ! elts(6)平均近点離角Mean anomaly at epoch ($M_0$)ラジアン
    ! elts(7)元期（エポック）Epoch of elements ($T_0$)TDB（秒）基準にする時間。M0を定義する時間、と言ってもいい。
    ! 今は、初期条件での位置と速度を出すだけなので0.0d0を代入すればよい。
    ! elts(8)重力定数Gravitational parameter ($\mu$)$km^3/s^2$。今はegm2008準拠でWGS84の値を使う。


    !ケプラー要素から計算したrv。これに誤差を足して初期糸と速度にする。単位はkm,km/s。
    real(8) :: ini_rv_gosa_zero(1:6)

    !誤差方向を代入する単位ベクトル。動径、速度、角運動量、アロングトラックの四つであるが、
    !一般的に直角座標系をなしている動径R、アロングトラックT、角運動量Nの方向で誤差を与える。
    real(8) :: vec_r(1:3),hat_vec_r(1:3),vec_v(1:3),hat_vec_v(1:3)
    real(8) :: vec_AM(1:3),hat_vec_AM(1:3),vec_alongtrack(1:3),hat_vec_alongtrack(1:3)


    !入力する位置誤差をkmに変更したもの。
    real(8) :: gosa_pos_km_dir_R,gosa_pos_km_dir_T,gosa_pos_km_dir_N
    !入力する速度誤差をkm/sに変更したもの。
    real(8) :: gosa_vel_kms_dir_R,gosa_vel_kms_dir_T, gosa_vel_kms_dir_N





    elts(1)=Kp6(1)*(1.0d0-Kp6(2))
    elts(2)=Kp6(2)
    elts(3)=Kp6(3)
    elts(4)=Kp6(4)
    elts(5)=Kp6(5)
    elts(6)=Kp6(6)
    elts(7)=0.0d0!いまはelts(6)の値での位置と速度を知りたいだけなので、elts(6)を定義する時刻elts(7)、
    !およびconicsの第二引数(経過時間)は両方とも0.0d0にしておく。

    !ITRFTTでの値を代入してはならない。GCRF-TCG系での変換をしているので。
    !elts(8)=para_mu_km3s2_ITRFTT !WGS84の地球のGMを代入する。この値は変わらないのでサブルーチンで代入するか悩ましい。
    elts(8)=para_mu_km3s2_GCRFTCG

     !出力はkm,km/s。xyz軸はGCRFの方向。
    !conicsはspiceのサブルーチンだけど、このサブルーチンは座標系の変換をしない。
    !そのため、どの座標系の値としてeltsを定義しているかで決まる。
    !call conics(elts, 0.0d0, initial_StateVector)    


call conics(elts, 0.0d0, ini_rv_gosa_zero)    

vec_r(1:3)=ini_rv_gosa_zero(1:3)
hat_vec_r(1:3)=vec_r(1:3)/norm2(vec_r)

vec_v(1:3)=ini_rv_gosa_zero(4:6)
hat_vec_v(1:3)=vec_v(1:3)/norm2(vec_v)

call gaiseki(hat_vec_r,hat_vec_v,vec_AM)
hat_vec_AM(1:3)=vec_AM(1:3)/norm2(vec_AM)

!alongtrackというのは角運動量×動径の方向。円軌道なら速度方向と一致する。
call gaiseki(hat_vec_AM,hat_vec_r,vec_alongtrack)
hat_vec_alongtrack(1:3)=vec_alongtrack(1:3)/norm2(vec_alongtrack)

!入力する位置誤差のcmをkmに変更。
gosa_pos_km_dir_R=gosa_pos_cm_dir_R_doukei*1.0d-5
gosa_pos_km_dir_T=gosa_pos_cm_dir_T_alongtrack*1.0d-5
gosa_pos_km_dir_N=gosa_pos_cm_dir_N_AM*1.0d-5
!入力する速度誤差のcm/sをkm/sに変更。
gosa_vel_kms_dir_R=gosa_vel_cms_dir_R_doukei*1.0d-5
gosa_vel_kms_dir_T=gosa_vel_cms_dir_T_alongtrack*1.0d-5
gosa_vel_kms_dir_N=gosa_vel_cms_dir_N_AM*1.0d-5


!誤差を足して初期位置と速度とする。
initial_StateVector(1:3)=ini_rv_gosa_zero(1:3)+gosa_pos_km_dir_R*hat_vec_r(1:3)&
&+gosa_pos_km_dir_T*hat_vec_alongtrack(1:3)+gosa_pos_km_dir_N*hat_vec_AM(1:3)

initial_StateVector(4:6)=ini_rv_gosa_zero(4:6)+gosa_vel_kms_dir_R*hat_vec_r(1:3)&
&+gosa_vel_kms_dir_T*hat_vec_alongtrack(1:3)+gosa_vel_kms_dir_N*hat_vec_AM(1:3)


end subroutine ini_kp6_to_rv_GCRF_TCG_gosa_ari



end module henkan_kp6_to_rv
