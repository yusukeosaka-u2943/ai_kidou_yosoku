# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/kidoukeisan_tougou.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/kidoukeisan_tougou.f90"
!> 20260305記。慣性系はGCRF,時間はTCGを使う。
!> 20260325記。全ての力、定数に対して、それが定義されている空間座標、時間軸を確認し、GCRF-TCGへの変換を施す。
!> 太陽と月の重力を計算するSpicetoolkitでの時空間軸はICRF3+TDBである。
!> GCRFとICRF3は、厳密に軸の方向が同じである。しかし、「1m」は同じではない。それは、光速度cを一定にするために、
!> 1秒の間隔がずれることが1mの定義をずらすためである。
!> これまでエフェメリス時間(ET)と言っていたのは実はTDBだった。
!> TDBは太陽系重心の時間で、地球近傍の軌道計算には向かない(20260305ここまで)。
!> 地球の高次の重力、空気抵抗、太陽と月の影響を考慮した軌道計算で、
!> 時間変化はDOPRI853で行う。
!> とりあえず、入力としてはUTCの時刻とケプ6。ケプ6のパラメーターはWGS84であるとする。？？？
program seimitsu_kidoukeisan
    use history_mlp_control, only: history_mlp_enabled, history_mlp_read_environment
    use history_mlp_server, only: run_history_mlp_server
    use StarsGravity_calc!太陽と月と内惑星の重力を計算するためのサブルーチンたち。
    use mod_solve_DOPRI853!DOPRI853で時間発展を計算。mod_sub_DOPRI853.f90のsolver_DOPRI853を呼ぶ。
    use teisuu_Stars,only : keisan_parameters_tentai !太陽と月と考える惑星のGMの値の変数を定義。
    use spice_interfaces, only : furnsh!,bodvcd!spicelib.libの関数の型をinterfaceで定義。コンパイル時の型チェックのため。

    use teisuu_EG!当初の使い方からかなり変わった。→max_nm、keisuu_C、keisuu_Sの定義。EGM2008のパラメーター。

    use mod_sub_force_EarthGravity_wind_GCRF_TCG, only : kettei_onoff_chikyuu_jyuuryoku,&
    & kettei_onoff_kuukiteikou

    use mod_sub_air_initial!空気抵抗の計算の初期化。多分。
    !use mod_rt_to_air_rho_v

    !read_swallcsvを実行する。
    use mod_read_swallcsv

   ! use mod_sofa!SOFAサブルーチンを使う。J2000→GCRFのiau_bi00,iau_fw2m。

    use class_eop_manager, only : load_eop_file!dut1,xp,ypのデータを読み込んでおく。クラスを定義するモジュール。

    !utc→tcgの変換henkan_utc_to_tcg(utc_str, tcg1, tcg2)を行う。初期時刻と終了時刻に対して。
    use mod_sub_utc_to_tcg, only : henkan_utc_to_tcg

    !20261007修正。UTCの日付の0時をユリウス日に変換する。
    use mod_sofa, only : iau_dtf2d



    !keisan_kikan_sec_TCGを与えるのに使う。
    use global_data_DOPRI853

    !海洋潮汐の初期値をクラス変数に格納するために使う。
    use mod_ocean_tide_class

    !CnmSnmの動的補正のonoff。
    use keisan_doutekihosei_CnmSnm, only : kettei_onoff_doutekihosei_CnmSnm



    !光圧の補正のonoffでの関数ポインターの指定に使う。
    use taiyou_fukusya_atsuryoku, only : kettei_onoff_taiyoufukusya_atsu


    !アルベド、熱放射のonoffでの関数ポインターの指定に使う。
    use mod_albedo_force, only : kettei_onoff_chikyuu_albedo, kettei_onoff_chikyuu_netsuhousya

    !一般相対論による補正のonoffでの関数ポインターの指定に使う。
    use hosei_ippansoutairon, only : kettei_onoff_ippansoutairon!判定するものだけを呼び出す。

    !ここではEGM2008の係数を読み取るサブルーチンだけを使う。
    !力を計算するときは、係数だけを読み取るようにする。
    !use readCnmSnmEGM2008, only : sub_readCnmSnmEGM2008

    !地球アルベドと赤外熱放射のフラックスデータ収集。
    !代表点での幾何学的量の計算。
    use mod_albedo_force, only : Read_albedo_and_sekigai,keisan_daihyouten



use mod_force_EG, only : keisan_hairetsu_nm


!ケプ6(と誤差)からGCRFTCGでの初期位置kmと速度km/sを計算するサブルーチン。
use henkan_kp6_to_rv, only : ini_kp6_to_rv_GCRF_TCG_gosa0,ini_kp6_to_rv_GCRF_TCG_gosa_ari

    !DTM2020の初期化。
    use m_dtm, only: init_dtm2020

!空気抵抗のモデルを決める関数ポインター。
use mod_rt_to_air_rho_v, only : kettei_air_model



    implicit none




    !初期値の変数。あとあと.inp形式にするかも。
    !入力のケプラー要素。普段使っているのと違うので注意。
    !real(8) :: Kp6(1:6)
    !Kp6(1)=a長半径(km)
    !Kp6(2)=e離心率
    !Kp6(3)=i軌道傾斜角(rad)
    !Kp6(4)=Omega昇交点赤経(rad)
    !Kp6(5)=omega近地点引数(rad)
    !Kp6(6)=M0計算開始時刻(utc)での平均近点角(rad)

    !初期位置、速度をGCRFの座標系に変換したもの。
    !位置がxyzでinitial_StateVector(1:3)(km)で、速度がvxvyvzでinitial_StateVector(4:6)(km/s)。
    real(8) :: initial_StateVector(1:6)    





!外部ファイルの読み込みに使う。
integer :: num_args
character(len=255) :: input_filename




! --- 変数宣言部に追加 ---
integer(8) :: count_start, count_end, count_rate
real(8)    :: elapsed_time_sec

!↓20261007修正。計算期間の特定とEOP読み込みのため。
! UTC開始日・終了日の年月日を、一時的に受け取る変数。
integer :: eop_iy, eop_im, eop_id

! 日付の読み取りとSOFA変換の成否を確認する。
integer :: eop_status

! SOFAが返す、その日のUTC 0時の2分割ユリウス日。
real(8) :: eop_jd1, eop_jd2

! EOP取得に必要な両端の日のMJD。
! 開始日－1日、終了日＋2日を格納する。
real(8) :: required_mjd_first, required_mjd_last
!↑20261007修正。計算期間の特定とEOP読み込みのため。


!並列化のときの共通データの読み込み。
    !EGM2008の係数データを読み込む。
    !計算で使うmax_nm次ではなく、データがあるmax_data_n次にする。
    call sub_readCnmSnmEGM2008(max_data_n)

    !↓test_sungravity.f90から持ってきた、プログラムの最初に一度だけ実行するサブルーチンの分。
    ! 1. カーネルの読み込み
    ! data/kernels.txt を読み込めば、その中で指定した tls や bsp も自動で読み込まれます
    !.exeの場所からの相対パスで書く。
    !SPICEの計算で使うデータファイルたちを読み込む。そのため、全てのSPICEツールの実行の
    !前に、このコマンドを実行しておく必要がある。これより上にSPICEのサブルーチンは書かない。
    call FURNSH('data/kernels.txt')

    !太陽、月のGMなど、天体のパラメーターをSPICEで計算する。
    call keisan_parameters_tentai()

!finals.all.iau2000.txtから、修正ユリウス日、PM-x [arcsec], PM-y [arcsec], UT1-UTC [seconds]の
!データを取得する。mjd,xp,yp,dut1を持つクラスを定義する。
!202061007削除。日付が決まってから読み込む。
!call load_eop_file("finals.all.iau2000.txt") !ファイルの場所は.exeができる場所。


!.ncファイルの代表点のITRFTT座標、法線ベクトル、面積を計算する。
call keisan_daihyouten()


!海洋潮汐の計算に使うデータを取得する。データファイルの場所は調整する。
call buncho_zentai_jittai%yomikomi_fes2014b("fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt")

    ! 空気抵抗の計算でパラメーターの読み込みなど一度だけ実行しておけばいい。
    ! inithwm,msisinitを実行する。
    call sub_air_initial_inithwm_msisinit()

    !DTM2020を使うために、計算の最初に一回だけ実行しておく。
    call init_dtm2020("DTM_2020_F107_Kp.dat")



!計算の初期条件を外部ファイルから読み込む。
    ! 1. コマンドライン引数の数をチェック
    num_args = command_argument_count()

    if (num_args == 1) then
        ! 引数が1つあれば、それをファイル名として取得
        call get_command_argument(1, input_filename)
    else if(num_args==0) then
        ! 引数がなければ、デフォルトのファイル名に限定しておく（親切設計）
        input_filename = "input.inp"
        write(*,*) "No argument provided. Using default: ", trim(input_filename)
    else
        write(*,*) "Error! Too many input files!"
        error stop
    end if

    ! 2. ここで初期値の読み込みサブルーチンを呼ぶ。teisuu_EGの下に書いておく。
    !変数たちにはsave,protectedをつける。
    call read_initial_coditions(trim(input_filename))

    !出力するファイル開く。ファイル名はread_initial_conditionsでinpから取得する。
    call openfiles()

!Anmの係数の計算。max_nmをread_initial_coditionsで決めてから実行すること。
call keisan_hairetsu_nm()


!上に移動。
    ! !↓test_sungravity.f90から持ってきた、プログラムの最初に一度だけ実行するサブルーチンの分。
    ! ! 1. カーネルの読み込み
    ! ! data/kernels.txt を読み込めば、その中で指定した tls や bsp も自動で読み込まれます
    ! !.exeの場所からの相対パスで書く。
    ! !SPICEの計算で使うデータファイルたちを読み込む。そのため、全てのSPICEツールの実行の
    ! !前に、このコマンドを実行しておく必要がある。これより上にSPICEのサブルーチンは書かない。
    ! call FURNSH('data/kernels.txt')

    ! !太陽、月のGMなど、天体のパラメーターをSPICEで計算する。
    ! call keisan_parameters_tentai()


! !finals.all.iau2000.txtから、修正ユリウス日、PM-x [arcsec], PM-y [arcsec], UT1-UTC [seconds]の
! !データを取得する。mjd,xp,yp,dut1を持つクラスを定義する。
! call load_eop_file("finals.all.iau2000.txt") !ファイルの場所は.exeができる場所。

!SPICETOOLKITは、ICRF3＋TDB。よって、J2000→GCRFの行列は不要。
!詳しく言うと、Spicetoolkitのpck00011.tpcに、
!     The SPICE PCK software that reads this file uses the label "J2000"
!     to refer to the ICRF; this is actually a mislabeling which has
!     been retained in the interest of backward compatibility. Using
!     data from this file, by means of calls to the SPICE frame
!     transformation routines, will actually compute orientation
!     relative to the ICRF.
!とある。spicetoolkitにおいて、J2000という名前を使っているけど、本当はICRFで正しいラベルではない。
!しかし、過去のデータとのつながりのためにそうせざるを得ないと書いてある。
!また、ICRF2以下である可能性については、ICRF3の運用が2019年で、このファイルが2022年であることから、考えにくい。
!時間軸に関しては
    ! In this file, the time arguments in expressions always refer to
    ! Barycentric Dynamical Time (TDB)
!とある。したがって、ここではspicetoolkitはICRF3+TDBであるとして扱う。

!     !太陽と月の重力の計算で、spicetoolkitを使う。
!     !spiceの座標系がJ2000なので、GCRFに変換する。
!     !J2000とGCRFは実用上ほぼ同一の座標系であるが、微妙に異なる。マイクロラジアンくらい？
!     !フレーム・バイアス（Frame Bias）と呼ばれる微小な回転行列で、これはsofaのライブラリに存在する。
!     ! J2000からGCRFへの回転行列 matrix_J2000toGCRF を作成する。
!     !temp_rbp,temp_rdp,temp_rpはこの回転を特徴づける出力値であるが、今は使わないので無視してよい。
!     !この回転行列は時間に依存しないので、ここで一回だけ計算しておく。
!     !matrix_J2000toGCRF自体はmoduletemp(改名予定)に移す。
 
!     ! 1. まずバイアス角（3つ）を取得
!     !    iau_BI00(dpsibi, depsbi, dra)
!     call iau_bi00(temp_rbp, temp_rdp, temp_rp)

!     ! 2. その3つの角を使って、3x3の回転行列 rb を作成する
!     !    iau_FW2M(dpsibi, depsbi, dra, 0.d0, rmat)
!     call iau_fw2m(temp_rbp, temp_rdp, temp_rp, 0.0d0, matrix_J2000toGCRF)

! !実際に表示してみればわかるけど、ほぼ対角行列。運用時はこの行列も定数モジュールにおいておいていいかもしれない。
! write(*,*) matrix_J2000toGCRF(1,1),matrix_J2000toGCRF(1,2),matrix_J2000toGCRF(1,3)
! write(*,*) matrix_J2000toGCRF(2,1),matrix_J2000toGCRF(2,2),matrix_J2000toGCRF(2,3)
! write(*,*) matrix_J2000toGCRF(3,1),matrix_J2000toGCRF(3,2),matrix_J2000toGCRF(3,3)




!各天体の重力を摂動で扱うかどうかを決める。GMは大した手間じゃないのでいつも計算する。
!特に太陽と月のGMは潮汐で計算するので、重力摂動とGMの計算を連動しないようにした。
!摂動の有無は入力ファイルで制御することにした。
! Sun_G_onoff=.true.
! Moon_G_onoff=.true.
! Mercury_G_onoff=.true.
! Venus_G_onoff=.true.
! Mars_G_onoff=.true.
! Jupiter_G_onoff=.true.
! Saturn_G_onoff=.true.
!引数の順番は太陽、月、水星、金星、火星、木星、土星だけど、キーワード引数で渡す。
call shokisettei_jyuuryoku_tentai( &
    &use_Sun=Sun_G_onoff, use_Moon=Moon_G_onoff,&
    &use_Mercury=Mercury_G_onoff, use_Venus=Venus_G_onoff,&
    &use_Mars=Mars_G_onoff, use_Jupiter=Jupiter_G_onoff, use_Saturn=Saturn_G_onoff)

! !変換が正しいのかは確認する。相対論効果で計算するので、あらかじめ変換して格納しておく。
! gm_Sun_GCRFTCG_km3s2=gm_Sun_ICRF3TDBsp_km3s2/(1.0d0-para_LG)


!上に持っていく。
! !海洋潮汐の計算に使うデータを取得する。データファイルの場所は調整する。
! call buncho_zentai_jittai%yomikomi_fes2014b("fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt")





!CnmSnmの動的補正を考慮するときはuse_doutekihosei_CnmSnm=.true.
call kettei_onoff_doutekihosei_CnmSnm(use_doutekihosei_CnmSnm)


!地球重力高次項を考慮するときはuse_chikyuu_jyuuryoku=.true.
call kettei_onoff_chikyuu_jyuuryoku(use_chikyuu_jyuuryoku)


!空気抵抗を考慮するときはuse_kuukiteikou=.true.
call kettei_onoff_kuukiteikou(use_kuukiteikou)

!空気抵抗がonのときだけ、モデルを決める。
call kettei_air_model(use_kuukiteikou,mojiretsu_air_model)



!光圧の補正を使うときはuse_hikariatsu=.true.
!use_taiyoufukusya=.true.
call kettei_onoff_taiyoufukusya_atsu(use_taiyoufukusya)

!地球アルベドを使うときはuse_chikyuu_albedo=.true.
call kettei_onoff_chikyuu_albedo(use_chikyuu_albedo)

!地球熱放射を使うときはuse_chikyuu_netsuhousya=.true.
call kettei_onoff_chikyuu_netsuhousya(use_chikyuu_netsuhousya)

!一般相対論の補正を使うときはuse_ippansoutairon=.true.
!use_ippansoutairon=.true.
!onoffは次のサブルーチンで決め、関数ポインターにサブルーチンを代入する。
!初期値ごとの並列化の時は、初期値ごとのonoffを第一引数、初期値ごとの関数ポインターを
!第二引数として渡すようにする。
call kettei_onoff_ippansoutairon(use_ippansoutairon)






    !↓初期値の代入。 
    !入力ファイルに移動。
    ! !初期時刻を文字列utcに'2026-01-28T12:00:00'の形式で与える。
    ! !初期時刻の接触軌道要素を位置、速度の初期値としてKp(1:6)で与える。
    ! !初期時刻、終了時刻はutcで与える。
    ! ! 入力：'YYYY-MM-DDTHH:MM:SS:NNNNNNNNN'
    ! utc_start='2024-02-29T12:00:00:000000000'
    ! utc_end='2024-02-29T12:10:00:000000000'
    
    !計算時間はこの範囲から決定する。
    call henkan_utc_to_tcg(utc_start, tcg1_day_start, tcg2_day_start)
    call henkan_utc_to_tcg(utc_end, tcg1_day_end, tcg2_day_end)
    !TCGでの計算期間を秒で与える。
    keisan_kikan_sec_TCG=((tcg1_day_end-tcg1_day_start)+(tcg2_day_end-tcg2_day_start))*86400.0d0
    !並列化の時、ケースごとのクラスには初期時刻としてtcg1_day_start, tcg2_day_startと
    !keisan_kikan_sec_TCGだけを渡しておけばいいと思う。

    !計算時間間隔が0以下だと止める。
    if(keisan_kikan_sec_TCG<=0.0d0)then
        write(*,*) "Error! end time < start time"
        error stop
    end if

!↓20261007修正。AI出力未確認。
! UTC開始日の年月日を取得する。
read(utc_start(1:10), '(i4,1x,i2,1x,i2)', iostat=eop_status) eop_iy, eop_im, eop_id

if (eop_status /= 0) error stop 'EOP: cannot read UTC start date.'

! 開始日のUTC 0時を2分割ユリウス日にする。
call iau_dtf2d('UTC', eop_iy, eop_im, eop_id, 0, 0, 0.0d0, eop_jd1, eop_jd2, eop_status)

if (eop_status /= 0) error stop 'EOP: invalid UTC start date.'

! JDからMJDへ変換し、補間用に前日まで含める。
required_mjd_first = (eop_jd1 - origin_ModifiedJulianDate) + eop_jd2 - 1.0d0


! UTC終了日の年月日を取得する。
read(utc_end(1:10), '(i4,1x,i2,1x,i2)', iostat=eop_status) eop_iy, eop_im, eop_id

if (eop_status /= 0) error stop 'EOP: cannot read UTC end date.'

! 終了日のUTC 0時を2分割ユリウス日にする。
call iau_dtf2d('UTC', eop_iy, eop_im, eop_id, 0, 0, 0.0d0, eop_jd1, eop_jd2, eop_status)

if (eop_status /= 0) error stop 'EOP: invalid UTC end date.'

! JDからMJDへ変換し、補間用に2日後まで含める。
required_mjd_last = (eop_jd1 - origin_ModifiedJulianDate) + eop_jd2 + 2.0d0


! 必要区間だけ読み込み、全日付・全項目が取得できるか確認する。
! 不足があれば、この中で停止する。
call load_eop_file("finals.all.iau2000.txt", required_mjd_first, required_mjd_last)
!↑20261007修正。



!地球アルベドと熱放射のフラックス(W/m^2)のデータを取得。計算開始時点の年月のデータだけを使う。
!もし計算時間が長くなるような運用を考えるときは、このサブルーチンも変更の必要あり。
!データ自体は2000年3月以降で利用可能。それより前の時刻を指定するとエラーで止まる。
!地球アルベドか熱放射の少なくともどちらかを使うときだけファイルを読み込むように変更20261008。
if(use_chikyuu_albedo .or. use_chikyuu_netsuhousya)then
call Read_albedo_and_sekigai(utc_start)
end if
!これは時刻など入力条件に依存しないので、プログラムの先頭で実行する。
! !.ncファイルの代表点のITRFTT座標、法線ベクトル、面積を計算する。
! call keisan_daihyouten()




    !入力ファイルに移動した。
    ! !初期座標、速度をITRF-UTCで与えるのなら、GCRF-TCGに変換する際にxp,ypの値を考慮して変換する必要がある。
    ! !今は実装していないけど。
    ! !この初期値はGCRFTCGで与えてある。eltsに渡すとき、elts(8)もGCRFTCGでのmuにする。
    ! !→sub_SunMoonGravity.f90で確認した。
    ! Kp6(1)=7000.0d0
    ! Kp6(2)=0.01d0
    ! Kp6(3)=0.5d0
    ! Kp6(4)=0.5d0
    ! Kp6(5)=0.5d0
    ! Kp6(6)=0.5d0

    !spiceではET=TDBで、今の計算はTCGを使うので、このサブルーチンでETに変換するのはしない。
    ! 初期の時刻、位置、速度をJ2000の座標系に変換。時間がEphemerisTime(s)で
    ! 位置がxyzでinitial_StateVector(1:3)(km)で、速度がvxvyvzでinitial_StateVector(4:6)(km/s)。
    ! call time_kp6_to_J2000(utc, Kp6, EphemerisTime, initial_StateVector) 

    !call ini_UTC_kp6_to_GCRF_TCG(utc_start, Kp6, tcg1_day, tcg2_day, initial_StateVector)
    !時刻の変換は別で行う。
    !GCRFTCG系で定義された初期ケプラー要素を、GCRFTCG系でのr,vに変換する。
if(use_gosa_initial)then!これがTのときは誤差を含めてrvを計算する。!誤差は入力ファイルから
    !受け取って、teisuu_EGから渡す。
    call ini_kp6_to_rv_GCRF_TCG_gosa_ari(Kp6, initial_StateVector)
else !誤差がないときは、そのまま変換する。
    call ini_kp6_to_rv_GCRF_TCG_gosa0(Kp6, initial_StateVector)
end if
    !↑初期値の代入。 


    !メインプログラムでの作業を増やさない。テストプログラムを作った項目ごとのサブルーチンで
    !作業をする。一番の問題はpiなど複数個所で定義している変数の競合を避けるため。
    ! !太陽のF10.7、地磁気のパラメーター。SW-ALL.csvを読むread_csv_dayのため。
    ! use msis_constants
    ! use mod_rt_to_air_rho_v
    ! !初期時刻での太陽のF10.7、地磁気のパラメーター。SW-ALL.csvを読む。
    ! !intent(out)のsfluxavg_msis, sflux_msis, ap_msisはmsis_constants.F90のmsis_constantsにおいた。
    ! !これらのパラメーターは初期値に対して一回計算しておけば、短い軌道計算では再計算不要。
    ! call read_csv_day(utc, sfluxavg_msis, sflux_msis, ap_msis)
    !call call_read_csv_day(utc_start)

    !これまでは、計算開始時刻でだけF107,apのデータを取得していた。
    !計算時間全体での必要なデータをあらかじめ全部取得しておき、各時刻での値を補間で得る。
    !そのため、開始時刻、終了時刻を引数に取るように変更する。
    !とるデータは、計算開始時刻の3日前から、終了時刻の日まで。
    !call call_read_csv_day2(utc_start,utc_end)
    
    !初期時刻、終了時刻、F10.7,apの値の配列は引数では渡さない。
    !引数では渡さないけど、使っているので初期条件より上には書かない。
    !pyをコマンド経由でたたいている。
!空気抵抗を計算するときだけ、宇宙天気データを読み込む。
if (use_kuukiteikou) then
    call read_swallcsv()
end if

write(*,*)  initial_StateVector


    !J2000の座標系で軌道計算を行う。DOPRIを使う。ファイル出力については
    !このサブルーチン内で制御している。
    !call solver_DOPRI853(EphemerisTime, initial_StateVector)


! --- 計測開始 ---
call system_clock(count=count_start, count_rate=count_rate)

    !GCRFの座標系、TCGの時間軸で軌道計算を行う。DOPRI853を使う。
    !第一引数だった時間を消した。初期時刻はtcg1,tcg2としてモジュールから呼び出すから。
    call history_mlp_read_environment()
    if (history_mlp_enabled) then
      call run_history_mlp_server(initial_StateVector, keisan_kikan_sec_TCG)
      stop
    end if
    call solver_DOPRI853(initial_StateVector)

! --- 計測終了 ---
call system_clock(count=count_end)


! 経過時間（秒）の計算
! ※ count_rate（1秒あたりのカウント数）で割ることで、秒単位に変換します。
elapsed_time_sec = dble(count_end - count_start) / dble(count_rate)

! 画面に出力
write(*, '("Calculation Time: ", F10.4, " seconds")') elapsed_time_sec

end program seimitsu_kidoukeisan
