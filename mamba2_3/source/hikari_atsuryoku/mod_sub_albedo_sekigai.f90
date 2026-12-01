module mod_albedo_force
    implicit none
    

!今月のalbedo反射フラックス(W/m^2)。Read_albedo_and_sekigaiからしか値を決定できない。
real(8), save, protected :: albedo_Wm2_kongetsu(1:180,1:360)
!今月の赤外熱放射のフラックス(W/m^2)。Read_albedo_and_sekigaiからしか値を決定できない。
real(8), save, protected :: sekigai_Wm2_kongetsu(1:180,1:360)

!代表点での外向きの法線ベクトル。keisan_daihyoutenからしか値を決定できない。
real(8), save, protected :: sotomuki_housen_daihyouten(1:180,1:360,1:3)
!代表点が含まれる区画の面積。keisan_daihyoutenからしか値を決定できない。
real(8), save,protected :: menseki_daihyouten_km2(1:180,1:360)
!代表点の座標。ITRFTTで。単位はkm。keisan_daihyoutenからしか値を決定できない。
real(8), save,protected :: pos_daihyouten_ITRFTT_km(1:180,1:360,1:3)

!> アルベド、熱放射の関数ポインターを定義するための入出力だけを定めた抽象的なサブルーチンを
!> 格納しておく抽象インターフェース。
abstract interface
    subroutine albedo_interface(in_r_ITRFTT_km, pos_Sun_ITRFTT_km,&
    &in_M_GCRFTCG_to_ITRFTT, Force_albedo_kms2_GCRFTCG)
        implicit none
        real(8), intent(in)    :: in_r_ITRFTT_km(1:3), pos_Sun_ITRFTT_km(1:3),&
        &in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
        real(8), intent(out) :: Force_albedo_kms2_GCRFTCG(1:3)
    end subroutine albedo_interface

    subroutine netsuhousya_interface(in_r_ITRFTT_km, &
    &in_M_GCRFTCG_to_ITRFTT, Force_netsuhousya_kms2_GCRFTCG)
    implicit none
    real(8), intent(in) :: in_r_ITRFTT_km(1:3)
    real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) :: Force_netsuhousya_kms2_GCRFTCG(1:3)
    end subroutine netsuhousya_interface    
end interface

! 地球反射光の関数ポインター。メインプログラムでセットするからsaveは不要なんだけど(プログラム終了まで残るので)、精神衛生上つけとく。
procedure(albedo_interface), pointer,save :: pointer_albedo_force => null()
!地球熱放射の関数ポインター。
procedure(netsuhousya_interface), pointer,save :: pointer_netsuhousya_force => null()


!メインプログラムで地球反射光の補正を使うときは
!pointer_albedo_force=>albedo_kasokudo_kms2_GCRFTCG
!とし、地球反射光の補正を使わないときは
!pointer_albedo_force=>dummy_albedo_kasokudo_kms2_GCRFTCG
!とする。
!力を計算するときは
!call pointer_albedo_force(in_TDBsp_sec,in_rv_GCRFTCG,kasokudo_kms2_GCRFTCG)
!とする。


!天頂角thetaでの積分をするんだけど、勉強も兼ねて積分のサブルーチンに
!関数を引数で渡す。そのための抽象インターフェースの定義。
abstract interface
    pure function hisekibun_kansuu(val_x) result(val_kansuu)
        real(8), intent(in) :: val_x
        real(8) :: val_kansuu
    end function hisekibun_kansuu
end interface



!このモジュール内からしか呼び出さないサブルーチン。
private :: calc_chiriido_to_sincos_lambda_prime_TOA
!区画の面積は解析的に求められるので不要になった。
! private :: kukaku_hisekibun
! private :: daikei_sekibun


contains


!> アルベドによる光圧を考慮するかのonoffの関数ポインター分岐。
subroutine kettei_onoff_chikyuu_albedo(log_chikyuu_albedo)
    logical, intent(in) :: log_chikyuu_albedo

    if ( log_chikyuu_albedo ) then
        pointer_albedo_force=>calc_albedo_force_kms2_GCRFTCG
        else!使わないとき
        pointer_albedo_force=>dummy_calc_albedo_force_kms2_GCRFTCG
    end if

end subroutine kettei_onoff_chikyuu_albedo


!> 熱放射による光圧を考慮するかのonoffの関数ポインター分岐。
subroutine kettei_onoff_chikyuu_netsuhousya(log_chikyuu_netsuhousya)
    logical, intent(in) :: log_chikyuu_netsuhousya
        
    if ( log_chikyuu_netsuhousya ) then
        pointer_netsuhousya_force=>calc_netsuhousya_force_kms2_GCRFTCG
        else!使わないとき
        pointer_netsuhousya_force=>dummy_calc_netsuhousya_force_kms2_GCRFTCG
    end if

end subroutine kettei_onoff_chikyuu_netsuhousya




!> 地球のアルベド反射と赤外熱放射のフラックス(W/m^2)のデータを収集する。計算時間が短いので、計算開始時刻の年月のデータを使う。
!> 配列albedo_Wm2_kongetsu(1:180,1:360),sekigai_Wm2_kongetsu(1:180,1:360)に格納することができる唯一のサブルーチンｑ。
subroutine Read_albedo_and_sekigai(in_utc_start)
    implicit none
    ! [入力] 計算開始日時（例: '2026-01-28T12:00:00:000000000' 固定仕様）
    character(len=*), intent(in)  :: in_utc_start

    
    character(len=4)   :: s_year
    character(len=2)   :: s_month
    character(len=512) :: cmd
    character(len=64)  :: dummy_str
    integer            :: int_chiriido, int_chirikeido, unit_num, stat, iostat1
    real(8)            :: dummy_lat, dummy_lon
    
    ! =================================================================
    ! 1. 固定フォーマットから年(1-4文字目)・月(6-7文字目)を安全に切り出し
    ! =================================================================
    s_year  = in_utc_start(1:4)
    s_month = in_utc_start(6:7)
    
    ! =================================================================
    ! 2. write文を使ってPython呼び出しコマンドを動的に組み立てる
    !    引数には切り出した年・月だけをスマートに渡します
    ! =================================================================
    write(cmd, '(A, A, A, A)') "python extract_albedo.py ", &
                               s_year, " ", s_month
    
    write(*, '(A, A)') ">>> [Albedo] Executing: ", trim(cmd)
    
    ! =================================================================
    ! 3. Pythonスクリプトをキック（終了するまでFortranは完全待機）
    ! =================================================================
    !wait=.true.にしているので、パイソンスクリプトの実行が終わるまで
    !このサブルーチンは次の行に進まない。
    call execute_command_line(trim(cmd), wait=.true., exitstat=stat)
    
    if (stat /= 0) then
        write(*, '(A, I0)') "Error: Python script failed with exit status: ", stat
        error stop
    end if
    
    ! =================================================================
    ! 4. 生成されたテキストファイルの一気読み
    ! =================================================================
    write(*, '(A)') ">>> [Albedo] Loading formatted text data..."
  
    !newunitを使うことで、番号を自動で安全に割り振る。
    !パイソンで作ったテキストファイルが存在しているはず。なのでstatus='old'
    open(newunit=unit_num, file="albedo_current_month.txt", &
         status='old', action='read', iostat=iostat1)
    
    if (iostat1 /= 0) then
        write(*, '(A, I0)') "Error: Cannot open albedo text file. iostat = ", iostat1
        error stop
    end if
    
    ! Python側が書き出したヘッダー3行（year=..., month=..., ido keido albedoflux）を読み飛ばす
    read(unit_num, *) dummy_str  
    read(unit_num, *) dummy_str  
    read(unit_num, *) dummy_str  
    
    ! 180x360マトリックスの読み込み
    do int_chiriido = 1, 180
        do int_chirikeido = 1, 360
            read(unit_num, *, iostat=iostat1) dummy_lat, dummy_lon, &
            &albedo_Wm2_kongetsu(int_chiriido, int_chirikeido), &
            &sekigai_Wm2_kongetsu(int_chiriido, int_chirikeido)
            if (iostat1 /= 0) then
                write(*, '(A, 2I5)') "Error: Data corruption detected at loop index: ", int_chiriido, int_chirikeido
                close(unit_num)
                error stop
            end if
        end do
    end do
    
    close(unit_num)
    write(*, '(A)') ">>> [Albedo] Array successfully loaded into memory!"
    


!     print *, "=== ALBEDO MEMORY DATA CHECK ==="
! print *, "Albedo [1,1]  :", albedo_Wm2_kongetsu(1,1)
! print *, "Albedo Maxval :", maxval(albedo_Wm2_kongetsu)
! print *, "Sekigai [1,1] :", sekigai_Wm2_kongetsu(1,1)
! print *, "Sekigai Maxval:", maxval(sekigai_Wm2_kongetsu)
! print *, "================================"
! stop

end subroutine Read_albedo_and_sekigai


!> 代表点での外向き法線のベクトルと代表点を含む区画の面積を与える。
!> sotomuki_housen_daihyouten(1:180,1:360,1:3),menseki_daihyouten(1:180,1:360),
!> pos_daihyouten_ITRFTT_km(1:180,1:360,1:3)を計算。
subroutine keisan_daihyouten()
    use teisuu_EG, only :  val_Delta_betaalpha,alpha_km_TOA,beta_km_TOA,e_alphabeta,&
    &henkan_do_to_rad,pi

    integer :: chiriido,int_chiriido
    integer :: int_chiriido_ue,int_chiriido_shita
    integer chirikeido
    !TOA楕円体での代表点のlambda'に関する量。lambda_prime_TOA自体は不要。
    real(8) :: S_lam_p_TOA,C_lam_p_TOA,val_CDelS
    !real(8) :: lam_p_TOA_shita,lam_p_TOA_ue
    real(8) :: sin_lam_p_TOA_1, cos_lam_p_TOA_1
    real(8) :: sin_lam_p_TOA_2, cos_lam_p_TOA_2
    real(8) :: sqrt1,sqrt2

    !代表する区画の面積。
    real(8) :: sekibun_km2

    real(8) :: rad_chishin_keido,Sphi,Cphi
   
    !検算。
    real(8) :: menseki_total,gosa,menseki_seikai


    ido: do chiriido = 1, 180

    !TOA楕円体でのpsibarを計算する。
    !まず地理緯度のラジアンを。
    !chiriido=1は-89.5°で、chiriido=180は89.5°。1°刻み。
    !地理緯度phinyoro=(-89.5+(i-1)pm 0.5)*pi/180で計算する。pm1は、区画の積分を
    !計算するための上下限。
    !これを、phinyoro=2(-89.5+i-1 pm0.5)*pi/360
    !=(2i-181 pm 1)*pi/360として計算し、TOAでのpsibarの計算にはこの整数部分
    !(2i-181 pm 1)を渡す。というのも、tan(phinyoro)などの計算の場合分けが
    !正確にできない可能性があるので。
    int_chiriido=2*chiriido-181!これにpi/360を掛けたものが地理緯度のラジアン値。
    !rad_chiriido=(-89.5d0+dble(chiriido-1))*henkan_do_to_rad
    !この整数からTOAでのlambda_prime_TOAのsin,cos。
    call calc_chiriido_to_sincos_lambda_prime_TOA(int_chiriido, S_lam_p_TOA, C_lam_p_TOA)

    ! !代表点のlambda_prime_TOAでのsin,cos。
    ! S_lam_p_TOA=sin(lambda_prime_TOA)
    ! C_lam_p_TOA=cos(lambda_prime_TOA)
    !法線ベクトルの計算に使う。
    val_CDelS=1.0d0/sqrt(C_lam_p_TOA**2+val_Delta_betaalpha**2*S_lam_p_TOA**2)


    !面積を求めるためのlam_p_TOA_shita,lam_p_TOA_ueを計算する。地理緯度が増える方向と
    !天頂角が増える方向が逆になっていることに注意。
    int_chiriido_ue=2*chiriido-181+1
    int_chiriido_shita=2*chiriido-181-1
    !この整数からTOAでのpsibarをラジアンで求める。
    call calc_chiriido_to_sincos_lambda_prime_TOA(int_chiriido_ue, sin_lam_p_TOA_1, cos_lam_p_TOA_1)
    call calc_chiriido_to_sincos_lambda_prime_TOA(int_chiriido_shita, sin_lam_p_TOA_2, cos_lam_p_TOA_2)
    !これで、積分する範囲(lam_p_TOA_shita,lam_p_TOA_ue)が求まった。

    !call daikei_sekibun(lam_p_TOA_shita,lam_p_TOA_ue,1000,kukaku_hisekibun,sekibun_km2)
sqrt1=sqrt(1.0d0-e_alphabeta**2*sin_lam_p_TOA_1**2)
sqrt2=sqrt(1.0d0-e_alphabeta**2*sin_lam_p_TOA_2**2)
!積分は解析的に実行できる。
sekibun_km2=henkan_do_to_rad*alpha_km_TOA**2*(&
&cos_lam_p_TOA_1*sqrt1/2.0d0-cos_lam_p_TOA_2*sqrt2/2.0d0&
&+((1.0d0-e_alphabeta**2)/(2.0d0*e_alphabeta))*&
&log((e_alphabeta*cos_lam_p_TOA_1+sqrt1)/(e_alphabeta*cos_lam_p_TOA_2+sqrt2))&
&)
!henkan_do_to_rad=pi/180である。

        keido: do chirikeido = 1, 360
        rad_chishin_keido=(dble(chirikeido)-0.5d0)*henkan_do_to_rad!地心経度に変換。
        !代表点の位置。
        Sphi=sin(rad_chishin_keido)
        Cphi=cos(rad_chishin_keido)
        
    pos_daihyouten_ITRFTT_km(chiriido,chirikeido,1)=alpha_km_TOA*S_lam_p_TOA*Cphi
    pos_daihyouten_ITRFTT_km(chiriido,chirikeido,2)=alpha_km_TOA*S_lam_p_TOA*Sphi
    pos_daihyouten_ITRFTT_km(chiriido,chirikeido,3)=beta_km_TOA*C_lam_p_TOA

        !代表点での外向き法線ベクトル。
    sotomuki_housen_daihyouten(chiriido,chirikeido,1)=val_Delta_betaalpha*S_lam_p_TOA*Cphi*val_CDelS
    sotomuki_housen_daihyouten(chiriido,chirikeido,2)=val_Delta_betaalpha*S_lam_p_TOA*Sphi*val_CDelS
    sotomuki_housen_daihyouten(chiriido,chirikeido,3)=C_lam_p_TOA*val_CDelS

        !代表点の区画の面積。経度に依らない。
    menseki_daihyouten_km2(chiriido,chirikeido)=sekibun_km2



        end do keido
    end do ido


    !検算。
    menseki_total=0.0d0
    ido1: do chiriido = 1, 180
        keido1: do chirikeido = 1, 360
            menseki_total=menseki_total+menseki_daihyouten_km2(chiriido,chirikeido)
        end do keido1
    end do ido1
    
    !楕円体の表面積全体との差を取る。
    menseki_seikai=2.0d0*pi*alpha_km_TOA**2*(&
&1.0d0+((1.0d0-e_alphabeta**2)/(2.0d0*e_alphabeta))*&
&log((1.0d0+e_alphabeta)/(1.0d0-e_alphabeta))&
&)
    gosa=menseki_total-menseki_seikai

write(*,*) "albedo menseki gosa=", gosa
write(*,*) "gosa/menseki=", gosa/menseki_seikai
!この誤差が10^-13くらいだったので、多分大丈夫。
!stop


end subroutine keisan_daihyouten

!> 地理緯度を表す整数int_chiriidoから、TOA楕円体でのlambda'を計算する。もともとはpsiという記号を与えていたけど変更した。
!> int_chiriido=2i-181pm1で、i=1~180。int_chiriidoは-180から180まで。
!> 地理緯度rad=int_chiriido*pi/360である。
!> このモジュールの外からは呼び出さないので、private属性をつけておく。
!> sin,cosの値だけを返し、lambda'自体は返さない。
subroutine calc_chiriido_to_sincos_lambda_prime_TOA(in_int_chiriido, sin_lambda_p_TOA, cos_lambda_p_TOA)
    use teisuu_EG, only : pi_waru_360,pi,&
    &val_D_ba,val_Delta_betaalpha,val_Q_alphaa
    integer, intent(in) :: in_int_chiriido
    real(8), intent(out) :: sin_lambda_p_TOA, cos_lambda_p_TOA

    real(8) :: chiriido_rad, lambda_rad
    real(8) :: Slambda,Clambda,val_CDS,keisuu2a,keisuu2b,keisuu2c,val_H,tan_lambda_prime

    !TOAでのlambda'の値。
    real(8) :: lambda_p_TOP_rad


    !プサイへの変換はtanを使う。
    if ( -180<in_int_chiriido .and. in_int_chiriido<0 ) then
        chiriido_rad=dble(in_int_chiriido)*pi_waru_360
        lambda_rad=atan((1.0d0/val_D_ba)/tan(chiriido_rad))+pi
    else if(0<in_int_chiriido .and. in_int_chiriido<180) then
        chiriido_rad=dble(in_int_chiriido)*pi_waru_360
        lambda_rad=atan((1.0d0/val_D_ba)/tan(chiriido_rad))
    else if(in_int_chiriido==-180)then
        !rad_psi=pi
        lambda_p_TOP_rad=pi
        sin_lambda_p_TOA=sin(lambda_p_TOP_rad)
        cos_lambda_p_TOA=cos(lambda_p_TOP_rad)
        return!psinyoroが求まったら以降は不要。
    else if(in_int_chiriido==0)then
        !rad_psi=pi/2.0d0
        lambda_p_TOP_rad=pi/2.0d0
        sin_lambda_p_TOA=sin(lambda_p_TOP_rad)
        cos_lambda_p_TOA=cos(lambda_p_TOP_rad)
        return
    else if(in_int_chiriido==180)then
        !rad_psi=0.0d0
        lambda_p_TOP_rad=0.0d0
        sin_lambda_p_TOA=sin(lambda_p_TOP_rad)
        cos_lambda_p_TOA=cos(lambda_p_TOP_rad)
        return
    else
        write(*,*) "error keisan_daihyouten,in_int_chiriido=", in_int_chiriido
        error stop
    end if
    !これでpsiが求まった。

    !この先に進むということは、rad_psiは0,pi/2,piのどれでもない。

    !地球楕円体の地表の点の地理緯度phi_nyoroから、psiを計算できた。
    !この点から楕円体に対する法線を外向きに伸ばして、TOA楕円体との交点を求める。
    !その交点が代表点である。
    Slambda=sin(lambda_rad)
    Clambda=cos(lambda_rad)

    !1/sqrt(Cpsi^2+D^2Spsi^2)
    val_CDS=1.0d0/sqrt(Clambda**2+val_D_ba**2*Slambda**2)
    !aH^2+bH+c=0のH>0の解を求める。
    keisuu2a=(val_D_ba**2*Slambda**2+Clambda**2/val_Delta_betaalpha**2)*val_CDS**2
    keisuu2b=2.0d0*val_D_ba*(Slambda**2+Clambda**2/val_Delta_betaalpha**2)*val_CDS
    keisuu2c=Slambda**2+val_D_ba**2*Clambda**2/val_Delta_betaalpha**2-val_Q_alphaa**2

    val_H=(-keisuu2b+sqrt(keisuu2b**2-4.0d0*keisuu2a*keisuu2c))/(2.0d0*keisuu2a)

!↓20261005修正。
    !tan lambda'の値。
    !もとはこうだった。
    !tan_lambda_prime=val_Delta_betaalpha*(1.0d0+val_D_ba*val_H*val_CDS)*Slambda&
    !&/(val_D_ba+val_H*Clambda*val_CDS)/Clambda
    !分母のClambdaが不要。精密軌道計算での座標変換やライブラリの説明.pdfのp46のtan lambda'の式。
    tan_lambda_prime=val_Delta_betaalpha*(1.0d0+val_D_ba*val_H*val_CDS)*Slambda&
    &/(val_D_ba+val_H*val_CDS)/Clambda    
!↑20261005修正。

    !Tan^{-1}でout_lambda_p_TOP_radを求める。これはTOA楕円体における代表点のlambda'。
    if(tan_lambda_prime>=0.0d0)then
        lambda_p_TOP_rad=atan(tan_lambda_prime)
    else
        lambda_p_TOP_rad=atan(tan_lambda_prime)+pi
    end if

        sin_lambda_p_TOA=sin(lambda_p_TOP_rad)
        cos_lambda_p_TOA=cos(lambda_p_TOP_rad)

    
end subroutine calc_chiriido_to_sincos_lambda_prime_TOA



!> 人工衛星の位置、太陽の位置、ともに瞬間値でITRFTTで与える。
!> アルベドでは地球の照っている面積が大きいため、月による遮蔽は無視する。 
subroutine calc_albedo_force_kms2_GCRFTCG(in_r_ITRFTT_km, pos_Sun_ITRFTT_km,&
    &in_R_GCRFTCG_to_ITRFTT, Force_albedo_kms2_GCRFTCG)
    use spice_interfaces, only : mtxv
    use teisuu_EG,only : pi,c_speedoflight_kms,delta_albedo,&
    &ratio_A_waru_m_km2kg_albedo,para_LG

    !アルベドのフラックスの平均値の扱いに対する補正。20261008。
    use teisuu_EG,only : keisuu_heikin_albedo



    real(8), intent(in) :: in_r_ITRFTT_km(1:3), pos_Sun_ITRFTT_km(1:3)
    real(8), intent(in) :: in_R_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) ::  Force_albedo_kms2_GCRFTCG(1:3)


    integer :: chiriido,chirikeido

    real(8) :: Force_albedo_kms2_ITRFTT(1:3)!ここではITRFTTで計算する。
 
    
    real(8) :: housen_vector(1:3), dir_P_to_Sun(1:3),cos_theta_sun
    real(8) :: dir_P_to_sat(1:3),hat_dir_P_to_sat(1:3),cos_theta_sat,rho2


    !ITRFTTで力を計算する。値を0に初期化する。
    Force_albedo_kms2_ITRFTT=0.0d0

    !それぞれの地理緯度、地理経度での代表点での値で計算する。
    do chiriido = 1, 180
        do chirikeido = 1, 360
            !代表点での外向き法線ベクトル。
            housen_vector(1:3)=sotomuki_housen_daihyouten(chiriido,chirikeido,1:3)
            !代表点から太陽に向かう単位ベクトル。
            dir_P_to_Sun(1:3)=pos_Sun_ITRFTT_km(1:3)-pos_daihyouten_ITRFTT_km(chiriido,chirikeido,1:3)
            !write(*,*) "dir_P_to_Sun=", norm2(dir_P_to_Sun)
            !規格化する。
            dir_P_to_Sun(1:3)=dir_P_to_Sun(1:3)/norm2(dir_P_to_Sun)

            cos_theta_sun=dot_product(housen_vector,dir_P_to_Sun)
            if(cos_theta_sun<=0.0d0)then
                cycle!夜側と判定し、力の計算は行わない。
            end if
            !ここに来たということは太陽的には昼側。


            !代表点から人工衛星に向かうベクトル。
            dir_P_to_sat(1:3)=in_r_ITRFTT_km(1:3)-pos_daihyouten_ITRFTT_km(chiriido,chirikeido,1:3)
            !単位ベクトル。代表点と人工衛星の間は距離も使うので、単位ベクトルを分ける。
            hat_dir_P_to_sat(1:3)=dir_P_to_sat(1:3)/norm2(dir_P_to_sat)

            cos_theta_sat=dot_product(hat_dir_P_to_sat,housen_vector)
            if(cos_theta_sat<=0.0d0)then
                cycle!人工衛星から代表点は地球の丸みで見えない。
            end if

            !cos_theta_sun,cos_theta_satが両方とも正の時、アルベドの力は作用する。
            rho2=dot_product(dir_P_to_sat,dir_P_to_sat)!代表点と人工衛星の距離の二乗。

            !dir_P_to_sat(1:3)の方向に力は作用する。
            Force_albedo_kms2_ITRFTT=Force_albedo_kms2_ITRFTT+&
            &albedo_Wm2_kongetsu(chiriido,chirikeido)*&
            &menseki_daihyouten_km2(chiriido,chirikeido)*&
            &cos_theta_sat*cos_theta_sun/rho2*hat_dir_P_to_sat



        end do
    end do

    !係数は最後に掛ける。
    !keisuu_heikin_albedoこれは、costhetasunを掛けることで、太陽フラックスの
    !積算値が平均値にならない問題を、人為的に補正する手段。緯度に依らず一律な係数をかける。
    !当初はこの値が1だったということになる。デフォルトでは4にする。
    !(AIによる)球面全体で夜側を含めた max(0,cos_theta_sun) の面積平均が1/4なので、
    !一律の近似補正として4を採用する。各地点の月平均を厳密に保存する補正ではない。
    Force_albedo_kms2_ITRFTT=Force_albedo_kms2_ITRFTT*(1.0d0+delta_albedo)&
    &*keisuu_heikin_albedo*ratio_A_waru_m_km2kg_albedo/(pi*c_speedoflight_kms)

    

    !計算した加速度をGCRFTCGに変換。
    !軸方向の回転。
    call mtxv(in_R_GCRFTCG_to_ITRFTT, Force_albedo_kms2_ITRFTT,Force_albedo_kms2_GCRFTCG)
    !スケール変換。まだForce_albedo_kms2_GCRFTCGの値はITRFTT系のままなので、
    !GCRFTCGのスケールに戻す。単位はkm/s^2なので、1-LGを掛ける。
    Force_albedo_kms2_GCRFTCG=Force_albedo_kms2_GCRFTCG*(1.0d0-para_LG)

end subroutine calc_albedo_force_kms2_GCRFTCG

!アルベドの力を使わないときのためのサブルーチン。
subroutine dummy_calc_albedo_force_kms2_GCRFTCG(in_r_ITRFTT_km, pos_Sun_ITRFTT_km,&
    &in_R_GCRFTCG_to_ITRFTT, Force_albedo_kms2_GCRFTCG)
    real(8), intent(in) :: in_r_ITRFTT_km(1:3), pos_Sun_ITRFTT_km(1:3)
    real(8), intent(in) :: in_R_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) ::  Force_albedo_kms2_GCRFTCG(1:3)
    Force_albedo_kms2_GCRFTCG(1:3)=0.0d0
end subroutine dummy_calc_albedo_force_kms2_GCRFTCG



!> 人工衛星の位置、太陽の位置、ともに瞬間値でITRFTTで与える。
!> 熱放射は常時一定であるとしている。 
subroutine calc_netsuhousya_force_kms2_GCRFTCG(in_r_ITRFTT_km, &
    &in_M_GCRFTCG_to_ITRFTT, Force_netsuhousya_kms2_GCRFTCG)
    use spice_interfaces, only : mtxv
    use teisuu_EG,only : pi,c_speedoflight_kms,delta_netsuhousya,&
    &ratio_A_waru_m_km2kg_netsuhousya,para_LG
    real(8), intent(in) :: in_r_ITRFTT_km(1:3)
    real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) :: Force_netsuhousya_kms2_GCRFTCG(1:3)


    integer :: chiriido,chirikeido

    real(8) :: Force_netsuhousya_kms2_ITRFTT(1:3)!ここではITRFTTで計算する。
 
    
    real(8) :: housen_vector(1:3)
    real(8) :: dir_P_to_sat(1:3),hat_dir_P_to_sat(1:3),cos_theta_sat,rho2


    !ITRFTTで力を計算する。値を0に初期化する。
    Force_netsuhousya_kms2_ITRFTT=0.0d0

    !それぞれの地理緯度、地理経度での代表点での値で計算する。
    do chiriido = 1, 180
        do chirikeido = 1, 360
            !代表点での外向き法線ベクトル。
            housen_vector(1:3)=sotomuki_housen_daihyouten(chiriido,chirikeido,1:3)
           

            !代表点から人工衛星に向かうベクトル。
            dir_P_to_sat(1:3)=in_r_ITRFTT_km(1:3)-pos_daihyouten_ITRFTT_km(chiriido,chirikeido,1:3)
            !単位ベクトル。代表点と人工衛星の間は距離も使うので、単位ベクトルを分ける。
            hat_dir_P_to_sat(1:3)=dir_P_to_sat(1:3)/norm2(dir_P_to_sat)

            cos_theta_sat=dot_product(hat_dir_P_to_sat,housen_vector)
            if(cos_theta_sat<=0.0d0)then
                cycle!人工衛星から代表点は地球の丸みで見えない。
            end if

            !cos_theta_satが正の時、熱放射の力は作用する。
            rho2=dot_product(dir_P_to_sat,dir_P_to_sat)!代表点と人工衛星の距離の二乗。

            !hat_dir_P_to_sat(1:3)の方向に力は作用する。
            Force_netsuhousya_kms2_ITRFTT=Force_netsuhousya_kms2_ITRFTT+&
            &sekigai_Wm2_kongetsu(chiriido,chirikeido)*&
            &menseki_daihyouten_km2(chiriido,chirikeido)*&
            &cos_theta_sat/rho2*hat_dir_P_to_sat



        end do
    end do

    !係数は最後に掛ける。
    Force_netsuhousya_kms2_ITRFTT=Force_netsuhousya_kms2_ITRFTT*(1.0d0+delta_netsuhousya)&
    &*ratio_A_waru_m_km2kg_netsuhousya/(pi*c_speedoflight_kms)

    

    !計算した加速度をGCRFTCGに変換。
    !軸方向の回転。
    call mtxv(in_M_GCRFTCG_to_ITRFTT, Force_netsuhousya_kms2_ITRFTT,Force_netsuhousya_kms2_GCRFTCG)
    !スケール変換。まだForce_albedo_kms2_GCRFTCGの値はITRFTT系のままなので、
    !GCRFTCGのスケールに戻す。単位はkm/s^2なので、1-LGを掛ける。
    Force_netsuhousya_kms2_GCRFTCG=Force_netsuhousya_kms2_GCRFTCG*(1.0d0-para_LG)

end subroutine calc_netsuhousya_force_kms2_GCRFTCG



!> 熱放射を考えないときのサブルーチン。
subroutine dummy_calc_netsuhousya_force_kms2_GCRFTCG(in_r_ITRFTT_km, &
    &in_M_GCRFTCG_to_ITRFTT, Force_netsuhousya_kms2_GCRFTCG)
    real(8), intent(in) :: in_r_ITRFTT_km(1:3)
    real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) ::  Force_netsuhousya_kms2_GCRFTCG(1:3)
    Force_netsuhousya_kms2_GCRFTCG=0.0d0
end subroutine dummy_calc_netsuhousya_force_kms2_GCRFTCG

! !> f(x)を、a<=x<=bを台形公式を使って積分する。入力引数は、a,b,関数fと、分割数n。
! subroutine daikei_sekibun(x_kagen,x_jyougen,num_bunkatsu,func_f,  sekibun_kekka)
!     real(8), intent(in) :: x_kagen,x_jyougen
!     integer,intent(in) :: num_bunkatsu
!     procedure(hisekibun_kansuu) :: func_f
!     real(8), intent(out) ::  sekibun_kekka

!     integer :: int_i
!     real(8) :: delta_x,val_x

!     delta_x=(x_jyougen-x_kagen)/dble(num_bunkatsu)

!     sekibun_kekka=(func_f(x_kagen)+func_f(x_jyougen))/2.0d0
    
!     do int_i = 1, num_bunkatsu-1
!         val_x=x_kagen+dble(int_i)*delta_x
!         sekibun_kekka=sekibun_kekka+func_f(val_x)        
!     end do

!     sekibun_kekka=sekibun_kekka*delta_x

! end subroutine daikei_sekibun

! !区画の面積を計算するための被積分関数。(pi/180)*alpha^2は、後で掛ける。
! pure function kukaku_hisekibun(in_psi) result(kansuu)
!     use teisuu_EG, only : val_Delta_betaalpha
!     real(8), intent(in) :: in_psi
!     real(8) :: kansuu

!     real(8) :: Spsi!,Cpsi

!     Spsi=sin(in_psi)
!     !Cpsi=cos(in_psi)

!     !kansuu=Spsi*sqrt(Cpsi**2+val_Delta_betaalpha**2*Spsi**2)
!     !cosの計算をせずに、下のように書き直した方が早い。
!     kansuu=Spsi*sqrt(1.0d0+(val_Delta_betaalpha**2-1.0d0)*Spsi**2)
    
! end function kukaku_hisekibun


end module mod_albedo_force