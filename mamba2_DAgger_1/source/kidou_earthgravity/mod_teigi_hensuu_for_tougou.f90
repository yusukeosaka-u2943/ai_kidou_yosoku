!> mod_teigi_hensuu.f90のファイル名変更。統合用に。
!> モジュール名もteisuuからteisuu_EGに変更した。
!> mod_teigi_hensuu.f90のteisuuとは一部違う(haba_hがないなど)。
!> 値を変えないものはparameter、変えるものはsave属性をつけておく。
!> 複数のサブルーチンにまたがって使うとき、saveをつけてないと値が消えてしまうことがある。
module teisuu_EG
    use msis_constants, only : rp!kind=rpのため。
    use dop853_module, only: wp => dop853_wp

    real(8),parameter :: pi=3.14159265358979323846d0



    !m^2の量をkm^2に変換する。
    real(8), parameter :: henkan_m2_to_km2=1.0d-6

! !軌道のずれの数値計算で使うルジャンドル関数のnの最大値。
! integer, parameter :: max_nm=50

! !本来ならteisuu_airに書くパラメーターだし、いずれ統合したいけど、
! !地球重力と空気抵抗を同じサブルーチンで計算するのでここに置いておく。
! real(8), parameter :: C_D_keisuu=2.0d0
! real(8), parameter :: Area_to_Mass_ratio_m2kg=0.1d0

! !地球アルベド、熱放射による光圧の計算で使うパラメーター。
! !反射、吸収を表す。値は0以上1以下。
! real(8), parameter :: delta_albedo=0.5d0
! !アルベドに対するA/m。m^2/kgで数字を与えて10^-6してkm^2/kgにするのが分かりやすいかも。。
! real(8), parameter :: ratio_A_waru_m_km2kg_albedo=0.1d0*henkan_m2_to_km2
! !熱放射に対する反射の係数(0以上1以下)。波長域が全然違うので、アルベドのと
! !同じ値にしない。アルベドは可視領域、熱放射は遠赤領域。
! real(8), parameter :: delta_netsuhousya=0.3d0
! real(8), parameter :: ratio_A_waru_m_km2kg_netsuhousya=0.05d0*henkan_m2_to_km2



!初期時刻、終了時刻をTCGに変換したもの。
real(8),save :: tcg1_day_start, tcg2_day_start
real(8),save :: tcg1_day_end, tcg2_day_end


!F10.7,apの値の内、計算期間に使いうるものをSW-ALL.csvから切り取って配列に格納したもの。
!SW-ALL.csvの元データは単精度でも、格納時には倍精度にしておく。
real(8), allocatable,save :: hairetsu_1day_sec_TCG(:),hairetsu_3h_sec_TCG(:), &
    &hairetsu_F107_81avg(:), hairetsu_F107_obs(:), hairetsu_ap_avg(:),hairetsu_ap_3h(:)
!DTM2020ではKpを使うので呼び出しで追加する。
real(8), allocatable,save :: hairetsu_kp_avg(:), hairetsu_kp_3h(:)
!20261010修正。dtm2020では過去の81日の平均値も使う。
real(8), allocatable, save :: hairetsu_F107_obs_last81avg(:)



!これらの配列の下限と上限の値。1dは一日ごとの、3hは3時間ごとの。
integer,save :: idx_1d_min, idx_1d_max
integer,save :: idx_3h_min, idx_3h_max

!↑並列化の時は定数にしない予定のもの。









!重力係数データのnの上限。
integer,parameter :: max_data_n=200
!重力係数データ総数。
integer,parameter :: int_NN=max_data_n*(max_data_n+1)/2+max_data_n-2

!Pnm,Pnmの微分は配列の大きさも定数を使って定義し、配列はここで定める。
!n=0,1の値は重力計算には使わないけど、漸化式がm固定してnを増やすので、n=0,1での値が計算で必要。
!max_nmを可変にするので、パラメーター属性は最小の方だけ。
integer, parameter :: min_n_Pnm=0
integer, parameter :: min_m_Pnm=0
!次の二つは入力ファイルの値を代入して計算する。
integer, save,protected :: max_n_Pnm!=max_nm
integer, save,protected :: max_m_Pnm!=max_nm





!↓旧teisuu_airから。20260520のコミットでteisuu_airは削除。
    !msiscalcにおいて、
    !磁気データとしてap(2:7)を使う。9番目だけ -1.0（Storm-time ap モード）にする。
    integer :: int_temp
    real(4), parameter :: my_switches(1:25) = [ (1.0, int_temp=1, 8), -1.0, (1.0, int_temp=10, 25) ]
 


    !hmw14でのダミー変数もここに移動する。stl,f107,f107aはhwm14では使ってない。
    real(4), parameter :: stl_dummy_hwm=0.0
    real(4), parameter :: f107_dummy_hwm=0.0
    real(4), parameter :: f107a_dummy_hwm=0.0

    !hwm14で使う地磁気指数。(1)は0だけど、(2)は計算で代入する。
    !初期値として0を与えておく。
    !calc_rt_to_rho_v3でしか使わないので、並列化の邪魔になるため戻した。
    !real(4) :: ap_hwm(1:2)=0.0!宣言文で初期値を与えるときに(1:2)と書くのはだめらしい。
!↑。旧teisuu_airから。



!zahyou_gosa_LMA.f90から。
!mu,hankeiの値はREADME_WGS84_2.pdfの値を使用。
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↓EGM2008で使うGM,aの値は、README_WGS84_2.pdfのものを使う。それ以外の場所で
!GM,aの値が必要になったとしても、ここでの数字を使いまわしていいわけではない。
!その計算ごとに基準となる定義があるので、それに従って使い分ける。例えば82/179の式(6.6)では
!地球の重力をspiceで計算する。
!mu=GMで、Gは万有引力定数、Mは地球の質量。km^3/s^2。
!README_WGS84_2.pdfより。
!IERS Conventions (2010).pdfのp19の文章
!As an example, the TT-compatible geocentric gravitational constant is 3.986004415...
!から、ITRFTT系での値であることが分かる。
real(8),parameter :: para_mu_km3s2_EGM2008_ITRFTT=3.986004415d5
!mod_sofaでGCRFTCGでの値に変換しておく。あとで一つのteisuuモジュールにまとめる。

!地球の赤道半径。km。EGM2008の数値に合わせておく。
!README_WGS84_2.pdfより。para_mu_km3s2と同じファイルに書いてあるので、ITRFTT系のはず。
real(8),parameter :: hankei_sekidou_a_earth_km_EGM2008_ITRFTT=6378.1363d0
!↑EGM2008で使うGM,aの値は、README_WGS84_2.pdfのものを使う。
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


!NGA STND 0036_1 0 0_WGS84.pdfの30/208に載ってる値。地球の大きさ、地理緯度などの計算では
!こっちの値を使う。
!EGM2008を定義するところと地球の赤道半径が少し違う値だった。
real(8), parameter :: a_km_WGS84_ITRFTT=6378.1370d0
real(8),parameter :: henpeiritsu_f_WGS84=1.0d0/298.257223563d0

!地球の極半径。km。
!これをb、赤道半径をaとして、b=a(1-f)。
real(8),parameter :: b_km_WGS84_ITRFTT=a_km_WGS84_ITRFTT*(1.0d0-henpeiritsu_f_WGS84)


!第一離心率e=sqrt(a^2-b^2)/aの二乗。e^2=f(2-f)である。
real(8), parameter :: nijyou_1e=henpeiritsu_f_WGS84*(2.0d0-henpeiritsu_f_WGS84)


!96/179にあるR_eの数字。地球の赤道半径の値として出てくる。EGM2008のaとも、
!同じファイルのa_Eとも違う値。しかし、固体潮汐の(6.6),(6.7)でのR_eの値として
!ここでだけ使う。式の場所は82/179,83/179。
real(8), parameter :: R_e_earth_km=6378.13655d0

!SSF_CG.pdfの185/243では
!The surface of the Earth as defined by the WGS-84 Earth Model.と書いてある。
!同じページにはa,bの値が書いてある。一方、上述のように
!NGA STND 0036_1 0 0_WGS84.pdfの30/208にはa,fの値があり、
!b=a(1-f)で計算される。よって、SSF_CG.pdfのbの値は直接は使わない。

!a_km_WGS84_ITRFTT,b_km_WGS84_ITRFTT,henpeiritsu_f_WGS84の値をそのまま使えばよい。
!アルベド、熱放射の計算ではこれらを使う。
! real(8), parameter :: a_km_WGS84=6378.1370d0
! real(8), parameter :: b_km_WGS84=6356.7523d0
!TOA楕円体の赤道半径alphaと極半径beta。190/243にある。
real(8), parameter :: alpha_km_TOA=6408.1370d0
real(8), parameter :: beta_km_TOA=6386.6517d0
!↑この数字要注意。
! 調査メモ（2026-10-08）：EBAFのフラックス基準面との対応は未確認。
! 現時点では以下の根拠により半径を変更せず、問題を保留する。
!
! [1] SSF Collection Guide（2013-06-19）、本文p.203、Term-39：
! TOAを約30 km上空の楕円体として定義し、
! a=6408.1370 km、b=6386.6517 kmを明記している。
! 現在の定数はこの定義と一致する。
! https://ceres.larc.nasa.gov/documents/collect_guide/pdf/SSF_CG_R2V1.pdf
!
! [2] CERES公式FAQ、"What is TOA?"：
! 約20 km上空と説明する一方、[1]と同じ楕円体・半径を記載。
! WGS84との差は赤道30 km、極約29.8994 kmなので、
! FAQ内の高度説明と半径には不整合がある。
! 文章・数値のどちらを訂正すべきかは未確認。
! https://ceres.larc.nasa.gov/resources/faqs/
!
! [3] EBAF Ed4.2/4.2.1 Data Quality Summary V8（2026-09-10）：
! 本文p.4（PDFの7ページ）でフラックスの基準高度を20 kmと説明。
! その箇所には曲面の方程式・長半径・短半径の指定はない。
! https://ceres.larc.nasa.gov/documents/DQ_summaries/CERES_EBAF_Ed4.2_DQS.pdf
!
! [4] CERES TOA Radiative Flux Reference Level、18-19ページ：
! 球形地球を仮定した、地表基準から20 km基準へのフラックス換算を示す。
! SSFについても20 kmのフラックス基準を扱っている。
! したがって、SSF説明書の30 km楕円体が、そのままSSFの
! フラックス基準面を意味するとは、この記述だけでは判断できない。
! この資料にも20 km基準面の楕円体半径の指定はない。
! https://asdc.larc.nasa.gov/documents/ceres/readme/ref_level_attach_B.pdf
!
! 未確認事項：
! 観測位置・角度を定義するTOA楕円体と、フラックスの20 km基準
! との対応、およびEBAFの値をこの楕円体上で積分する際の換算要否。
! 確認した資料では、EBAF専用の別の曲面方程式は見つかっていない。
! ただし、これは現在の実装の正しさを証明するものではない。
!調査メモここまで。


real(8), parameter :: val_D_ba=1.0d0-henpeiritsu_f_WGS84!=b_km_WGS84/a_km_WGS84である。
real(8), parameter :: val_Delta_betaalpha=beta_km_TOA/alpha_km_TOA
real(8), parameter :: val_Q_alphaa=alpha_km_TOA/a_km_WGS84_ITRFTT

!TOA楕円体の第一離心率e=sqrt(alpha^2-beta^2)/alpha=sqrt(1-Delta^2)。
real(8), parameter :: e_alphabeta=sqrt(1.0d0-val_Delta_betaalpha**2)


!地球の自転の角速度(rad/s)。IERS Conventions (2010).pdfのp19の表1.2より。単位系不明。
!https://link.springer.com/article/10.1007/BF01234311→BF01234311.pdf
!これを見ればわかる？IERSconventionには明記がなかった。でも多分TT。SI単位系らしいから。
!NGA STND 0036_1 0 0_WGS84.pdfの30/208にも載っている数字。
!real(8), parameter :: omega_jiten_WGS84_ITRFTT=7.292115d-5
!18/179の表にある。地球の回転角の平均値。回転数(rev)/一日。
!この一日は厳密に86400秒である。
real(8), parameter :: dtheta_dday=1.00273781191135448d0
!従って、平均自転角速度は次のようになる。
real(8), parameter :: omega_jiten_WGS84_ITRFTT=dtheta_dday*2.0d0*pi/86400.0d0
!この値は、19/179の7.292115d-5(rad/s)を精密にした値である。


!EGM2008の読み込みはsub_readCnmSnmEGM2008で行う。
! !EGM2008の重力係数。動的補正を行ったもので重力場を計算する。
! real(8),save :: keisuu_C_EGM2008(2:max_nm,0:max_nm)
! real(8),save :: keisuu_S_EGM2008(2:max_nm,0:max_nm)

!mod_def_force_dxdt.f90に移動する。
! !固体地球潮汐による動的な変化の配列。瞬間値を計算する。
! !(n,m)=(2,0),(2,1),(2,2),(3,0),(3,1),(3,2),(3,3),(4,0),(4,1),(4,2)だけを考える。
! !IERS Conventions (2010).pdfの82/179の式(6.6)とその次の式(6.7)を実装した。
! real(8),save :: Delta_kotai_Cnm(2:4,0:3)
! real(8),save :: Delta_kotai_Snm(2:4,0:3)

!dxdtの所に移した。
! !94/179の補正式。固体地球極、海洋極潮汐の補正はこの二つだけ。
! real(8),save :: Delta_kyoku_C21
! real(8),save :: Delta_kyoku_S21


! !動的補正を受けて、重力の計算に使う係数。
! real(8),save :: keisan_Cnm(2:max_nm,0:max_nm)
! real(8),save :: keisan_Snm(2:max_nm,0:max_nm)


!力の大きさを比較するためのデバッグ用の変数。
real(8),save :: taihi_kasokudo_chikyuu_jyuuryoku_kms2,taihi_kasokudo_air_kms2,&
&taihi_kasokudo_Stars_kms2,taihi_kasokudo_taiyoufukusya_kms2,&
&taihi_kasokudo_albedo_kms2,taihi_kasokudo_netsuhousya_kms2,&
&taihi_kasokudo_ippansoutairon_kms2,taihi_kasokudo_main_jyuuryoku_kms2




!EGM2008の重力係数。
!protected属性をつけることで、下のサブルーチン以外からの万一の代入を防ぐ。
!またsaveをつけているのは、並列化の時の計算スレッド作成時にメモリ確保が途切れる可能性をつぶすため。
!module readCnmSnmEGM2008から戻した。
real(8),allocatable, save, protected :: keisuu_Cnm_EGM2008(:,:)
real(8),allocatable, save, protected :: keisuu_Snm_EGM2008(:,:)



!度数法からラジアンへの変換。
real(8), parameter :: henkan_do_to_rad=pi/180.0d0

!ラジアンから度数法への変換。
real(8), parameter :: henkan_rad_to_do=180.0d0/pi

!kmのものをcmにする。つまり10^5する。
real(8), parameter :: henkan_km_to_cm=1.0d5


!↓固体潮汐の計算で使用。
!Love数。固体潮汐によるCnm,Snmへの補正の係数。
!IERS Conventions (2010).pdfの83/179の表のデータ。
!n=2についてはAnelasticを使う。n=3はElasticしかないので、それを使う。
complex(8), parameter :: imag_unit=(0.0d0,1.0d0)!虚数単位。

complex(8), parameter :: Love_k2_anel(0:2)=&
&[(0.30190d0, -0.00000d0), (0.29830d0, -0.00144d0),(0.30102d0, -0.00130d0)]

real(8), parameter :: Love_k3_ela(0:3)= [0.093d0,0.093d0,0.093d0,0.094d0] 


real(8), parameter :: Love_k2plus_for_n4_anel(0:2)=&
&[-0.00089d0, -0.00080d0, -0.00057d0]
!↑固体潮汐の計算で使用。

!修正ユリウス日の起点(AD1858/11/17午前0時)を、ユリウス日で表した数字。
real(8), parameter :: origin_ModifiedJulianDate=2400000.5d0

!↓極潮汐の計算で使用。海洋潮汐でも使用。
real(8), parameter :: JulianDate_J2000=2451545.0d0
real(8), parameter :: henkan_year_to_day=365.25d0
real(8), parameter :: henkan_century_to_day=36525.0d0


!115/179の表7.7のデータ。極運動xp,ypの平均値を計算する式の係数。
real(8), parameter :: xpbar0=23.513d0
real(8), parameter :: xpbar1=7.6141d0
real(8), parameter :: ypbar0=358.891d0
real(8), parameter :: ypbar1=-0.6287d0

!ラジアンからsecondofarcへの変換。
real(8), parameter :: henkan_radian_to_secondofarc=(180.0d0/pi)*3600.0d0
!ラジアンからミリsecondofarcへの変換。
real(8), parameter :: henkan_radian_to_millisecondofarc=henkan_radian_to_secondofarc*1000.0d0
!↑極潮汐の計算で使用。


!↓mod_sofaから移動してきた。
    !1arcsec=1/3600°の量をラジアンに変換する。xp,ypのradでの値を求めるのに使う。
    real(8), parameter :: arcsec_to_radian= pi/(180.0d0*3600.0d0)

    !IERS Conventions (2010).pdfの40/179、(4.15)参照。
    !GCRFTCGとITRFTTの間の長さのスケーリング補正値。
    real(8),parameter :: para_LG=6.969290134d-10

    !TCG,TCB間のスケール換算係数。18/179の値。
    real(8), parameter :: para_LC=1.48082686741d-8

real(8),parameter :: para_mu_km3s2_GCRFTCG=para_mu_km3s2_EGM2008_ITRFTT/(1.0d0-para_LG)
!↑mod_sofaから移動してきた。



!↓一般相対論の補正サブルーチンで定義した変数たちを移動してきた。
    !155/179の(10.12)の式に出てくるパラメーター。
    !ポストニュートン力学パラメーター。一般相対論なら1。
    real(8),parameter :: PPN_beta=1.0d0
    real(8),parameter :: PPN_gamma=1.0d0
    !地球の角運動量の大きさ(156/179)。空間がGCRFなので、対応する時間軸はTCGのはず。
    !ただ、この値自体が精度が低く、またこれが寄与する項の加速度も小さいので、
    !時間軸のスケール変換は意味がない。
    real(8),parameter :: ookisa_J_km2s=980.0d0


    !光速度
    real(8),parameter :: c_speedoflight_kms=299792.458d0
!↑一般相対論の補正サブルーチンで定義した変数たちを移動してきた。





    !アルベド、熱放射の地球グリッドの計算に使う。
    real(8), parameter :: pi_waru_360=pi/360.0d0

!太陽と月の見かけの大きさには限界があるので、phiがある値より大きい、つまりcos phiが
!ある値より小さければ、確実に太陽と月は重なっておらず、遮蔽は起こらない。
!その閾値がanzen_syahei_0である。この値でいいのかは未検証。
real(8), parameter :: anzen_syahei_theta=0.99d0


    !teisuu_Starsから移動してきた。
    !SPICEでの天体を表す数字。pck00011.tpc.txtにある。
    integer, parameter :: num_Mercury=1
    character(len=*), parameter :: str_Mercury="1"
    integer, parameter :: num_Venus=2
    character(len=*), parameter :: str_Venus="2"
    integer, parameter :: num_Mars=4
    character(len=*), parameter :: str_Mars="4"
    integer, parameter :: num_Jupiter=5
    character(len=*), parameter :: str_Jupiter="5"
    integer, parameter :: num_Saturn=6
    character(len=*), parameter :: str_Saturn="6"
    integer, parameter :: num_Sun=10
    character(len=*), parameter :: str_Sun="10"
    integer, parameter :: num_Moon=301
    character(len=*), parameter :: str_Moon="301"
    !地球は、太陽と月のGMの値の比率を計算するためだけに使う。
    integer, parameter :: num_Earth=399

    !時間発展の出力ファイルの番号。数字で指定すると変更時に別のファイルを見落とすことがあるので。
    integer,save,protected :: number_outtext

    !各時刻での加速度の出力ファイルの番号。
    integer,save,protected :: number_outtext_force

    !軌道データと加速度の瞬間値の出力ファイル名。
character(len=128), save, protected :: namae_kidou_data
character(len=128), save, protected :: namae_kasokudo_data




    !↓太陽輻射圧のteisuu_hikari_atsuから持ってきた。データ移動元のサブルーチンは廃棄する。
    !太陽定数を光速で割ったもの。単位はW/m2で、時間軸はTCB。
    !kmではなくmであることと、TCBでありTCGではないことに注意。
    !Nの方にもmがあることに注意。
    real(8), parameter :: Psun_Nm2_TCB=4.56d-6!値未確認。
    !1天文単位。太陽定数が1天文単位での値として定まっているので。
    !18/179の表1.1より。TDBであることが明記されている。
    real(8), parameter,private :: tenmontanni_km_TDB=149597870.7d0

    !TCGに変換しておく。N/m^2=kg/ms^2。kmへの変換はここではしない。
    real(8), parameter :: Psun_kgms2_TCG=Psun_Nm2_TCB*(1.0d0-para_LC)**3
    !天文単位がTDBなので、1-LGで割る。
    real(8), parameter :: tenmontanni_km_TCG=tenmontanni_km_TDB/(1.0d0-para_LG)

    !この値は入力ファイルから決めることにする。
    ! !太陽の光圧に対する表面の材料の反射係数。
    ! real(8), parameter :: keisuu_hansya_Cr=1.0d0
    ! !太陽の光圧に対する面積質量比。空気抵抗と考えるべき断面の方向が違うので、
    ! !後々別の値になるだろうし、また時間にも依存した値になると思う。
    ! !そのためとりあえず別の定数として用意しておく。変数化は後で。
    ! !これのmはGCRFTCGで。
    ! real(8),parameter :: ratio_Am_m2kg_GCRFTCG_taiyou_hikari=0.1d0

    !太陽光を完全に遮断する大気の厚さr_Lと、太陽光が完全に透過する高度r_Hの定義。
    !ITRFTTで定義する。
    real(8), parameter :: hantei_r_LOW_km_ITRFTT=20.0d0
    real(8), parameter :: hantei_r_HIGH_km_ITRFTT=100.0d0


    !README_WGS84_2.pdfより。←修正20260602。
    !!NGA STND 0036_1 0 0_WGS84.pdfの30/208に載ってる値。高度などはWGS84のa,bを使う。
    !teisuu_EGにある地球の赤道半径、極半径の値を、GCRFTCGに変換。
    !TTの長さをTCGの長さに変えるので、1-LGで割る。
    real(8),parameter :: hankei_sekidou_earth_km_GCRFTCG&
    &=a_km_WGS84_ITRFTT/(1.0d0-para_LG)
    real(8),parameter :: hankei_kyoku_earth_km_GCRFTCG&
    &=b_km_WGS84_ITRFTT/(1.0d0-para_LG)

    !地球の赤道半径aに、高度条件の高い方r_Hを足したa+r_H。
    real(8), parameter :: kanzen_hiru_r2_km_GCRFTCG&
    &=hankei_sekidou_earth_km_GCRFTCG+hantei_r_HIGH_km_ITRFTT/(1.0d0-para_LG)

    real(8),parameter :: kanzen_yoru_r1_km_GCRFTCG&
    &=hankei_kyoku_earth_km_GCRFTCG+hantei_r_LOW_km_ITRFTT/(1.0d0-para_LG)

    !↑太陽輻射圧のteisuu_hikari_atsuから持ってきた。データ移動元のサブルーチンは廃棄する。



    !EGM2008の値ではない。80/179の表6.4の値。
    !C20,C21,S21はEGM2008の値を使わない(潮汐を足す値としても使わない)。
    real(8),parameter :: C20_J2000_eq64=-0.48416948d-3



    !入力ファイルから受け取る初期条件の変数。メインプログラムからこっちに移動した。
    real(8),save,protected :: Kp6(1:6)
    !読み込みだけに使う。
    real(8),private :: a_km, rishin_e, i_rad, LargeOmega_rad, small_omega_rad, heikin_M0_rad
    !Kp6(1)=a長半径(km)
    !Kp6(2)=e離心率
    !Kp6(3)=i軌道傾斜角(rad)
    !Kp6(4)=Omega昇交点赤経(rad)
    !Kp6(5)=omega近地点引数(rad)
    !Kp6(6)=M0計算開始時刻(utc)での平均近点角(rad)これはspiceのサブルーチンに合わせている。
    !自分がよく使う真近点角ではない。


    !初期時刻出力のためにメインプログラムからここに移動。
    character(len=128),save,protected :: utc_start
    !計算終了時刻。
    character(len=128),save,protected :: utc_end
    !値を記録する時間間隔(TCG秒)。
    real(wp), save, protected :: dt_out

    !CnmSnmの動的補正をするかどうかを決める。Tでする。Fでしない。
    logical,save,protected :: use_doutekihosei_CnmSnm

    !各天体の重力を摂動で扱うかどうかを決める。Tで使う。Fで使わない。
    logical,save,protected :: Sun_G_onoff,Moon_G_onoff,Mercury_G_onoff,Venus_G_onoff
    logical,save,protected :: Mars_G_onoff,Jupiter_G_onoff,Saturn_G_onoff


    !地球重力の高次項を考慮するかの論理変数。Tで使う。Fで使わない。
    logical,save,protected :: use_chikyuu_jyuuryoku


    !空気抵抗を考慮するかの論理変数。Tで使う。Fで使わない。
    logical,save,protected :: use_kuukiteikou

    !空気抵抗で使う密度と風速の計算モデルを決める。
    character(len=50),save,protected :: mojiretsu_air_model

    !DTM2020の全大気密度に時間変化しない無次元係数Sを掛ける。既定はOFF。
    logical,save,protected :: use_dtm_density_scale=.false.
    real(8),save,protected :: dtm_density_scale_S=1.0d0


    !光圧を使うかどうかの論理変数。Tで使う。Fで使わない。
    logical,save,protected :: use_taiyoufukusya


    !地球アルベドの力を使うかどうかの論理変数。Tで使う。Fで使わない。
    logical,save,protected :: use_chikyuu_albedo

    !地球熱放射の力を使うかどうかの論理変数。Tで使う。Fで使わない。
    logical,save,protected :: use_chikyuu_netsuhousya


    !一般相対論補正を使うかのロジカル変数。Tで使う。Fで使わない。
    !使うときは155/179の(10.12)を実装したサブルーチンに関数ポインターを当てる。
    !使わないときは単に0を返すダミーサブルーチンに当てる。
    logical,save,protected :: use_ippansoutairon


!軌道のずれの数値計算で使うルジャンドル関数のnの最大値。
integer, save,protected :: max_nm



!空気抵抗における係数と面積質量比。
real(8), save,protected :: C_D_keisuu!=2.0d0
real(8), save,protected :: Area_to_Mass_air_m2kg!=0.1d0


    !太陽の光圧に対する表面の材料の反射係数。
    real(8), save,protected :: keisuu_hansya_Cr!=1.0d0
    !太陽の光圧に対する面積質量比。空気抵抗と考えるべき断面の方向が違うので、
    !後々別の値になるだろうし、また時間にも依存した値になると思う。
    !そのためとりあえず別の定数として用意しておく。変数化は後で。
    !これのmはGCRFTCGで。
    real(8), save, protected :: Area_to_Mass_taiyou_m2kg_GCRFTCG!=0.1d0



!地球アルベド、熱放射による光圧の計算で使うパラメーター。
!反射、吸収を表す。値は0以上1以下。
real(8), save,protected :: delta_albedo!=0.5d0
!アルベドに対するA/m。m^2/kgで数字を与えて10^-6してkm^2/kgにするのが分かりやすいかも。。
real(8), save,protected :: ratio_A_waru_m_km2kg_albedo!=Area_to_Mass_albedo_m2kg*henkan_m2_to_km2
real(8), private :: Area_to_Mass_albedo_m2kg!=0.1d0読み込み専用。

!熱放射に対する反射の係数(0以上1以下)。波長域が全然違うので、アルベドのと
!同じ値にしない。アルベドは可視領域、熱放射は遠赤領域。
real(8), save,protected :: delta_netsuhousya!=0.3d0
real(8), save,protected :: ratio_A_waru_m_km2kg_netsuhousya!=Area_to_Mass_netsuhousya_m2kg*henkan_m2_to_km2
real(8), private :: Area_to_Mass_netsuhousya_m2kg!=0.05d0読み込み専用。


!初期位置、速度にケプラー要素だけでなく誤差も考慮するときはT。ケプラー要素だけのときはF。
logical, save, protected :: use_gosa_initial
real(8), save,protected :: gosa_pos_cm_dir_R_doukei,gosa_pos_cm_dir_T_alongtrack,gosa_pos_cm_dir_N_AM
real(8), save,protected :: gosa_vel_cms_dir_R_doukei,gosa_vel_cms_dir_T_alongtrack,gosa_vel_cms_dir_N_AM



    !アルベドのフラックスの平均値の扱いに対する補正。20261008。
    real(8), save, protected ::  keisuu_heikin_albedo=4.0d0

contains 

!> 記録用のファイルを開く。ファイル名もinpファイルで指定する。
subroutine openfiles()
    
    !newunit=にして、安全な番号を自動で割り振る。
    open(newunit=number_outtext, file=namae_kidou_data, status='replace')
    
    open(newunit=number_outtext_force, file=namae_kasokudo_data, status='replace')


end subroutine openfiles




    subroutine read_initial_coditions(inputfilename)
        !do_outが数字であることの判定に使う。正直、こんなガードを設定する必要があるとは思えないけど。
        use, intrinsic :: ieee_arithmetic, only : ieee_is_finite

        character(len=*), intent(in) :: inputfilename
        integer :: ios,iunit

        !登録されているネームリストの箱と中身の変数。
        
        !こいつらはprivate。読み込み専用の変数。ほかで使うときはkp6の形で与える。        
        namelist /initial_kp6/  a_km, rishin_e, i_rad, LargeOmega_rad, small_omega_rad, heikin_M0_rad,&
                    &use_gosa_initial, &
                    & gosa_pos_cm_dir_R_doukei,gosa_pos_cm_dir_T_alongtrack,gosa_pos_cm_dir_N_AM, &
                    & gosa_vel_cms_dir_R_doukei,gosa_vel_cms_dir_T_alongtrack,gosa_vel_cms_dir_N_AM

        namelist /keisan_jikan/ utc_start, utc_end, dt_out
        
        namelist /setsudou_onoff/ use_doutekihosei_CnmSnm, use_chikyuu_jyuuryoku,use_kuukiteikou,&
                    &Sun_G_onoff,Moon_G_onoff,Mercury_G_onoff,Venus_G_onoff,Mars_G_onoff,&
                    & Jupiter_G_onoff,Saturn_G_onoff,use_taiyoufukusya,use_ippansoutairon,&
                    &use_chikyuu_albedo,use_chikyuu_netsuhousya,max_nm,mojiretsu_air_model,&
                    &use_dtm_density_scale
        
        namelist /physics_parameters/ C_D_keisuu,Area_to_Mass_air_m2kg,delta_albedo,Area_to_Mass_albedo_m2kg,&
                    &delta_netsuhousya,Area_to_Mass_netsuhousya_m2kg,&
                    &keisuu_hansya_Cr, Area_to_Mass_taiyou_m2kg_GCRFTCG,&
                    &keisuu_heikin_albedo,dtm_density_scale_S


        namelist /syuturyoku_file_namae/ &
                    &namae_kidou_data, namae_kasokudo_data

        !新しい項目を省略した既存のinpは、読み直し時も従来どおり係数なしにする。
        use_dtm_density_scale=.false.
        dtm_density_scale_S=1.0d0

        !ファイルを開く。
        open(newunit=iunit, file=inputfilename, status='old', action='read', iostat=ios)
        if (ios /= 0) then
            print *, "Fatal Error: Cannot open input file: ", trim(inputfilename)
            error stop
        end if

        rewind(iunit)
        read(iunit, nml=initial_kp6, iostat=ios)
        if (ios /= 0) then
            print *, "Fatal Error: Failed to match variables in [&initial_kp6]"
            error stop
        end if

        rewind(iunit)!このrewindは常に先頭に巻き戻らせることで、先頭から探させる。
        !そうすると、inpファイルでのnmlの順番とここでの順番が対応していなくても動く。
        !rewindがないと、ここでreadするnmlの順番はinpファイルに完全に一致している必要がある。
        read(iunit, nml=keisan_jikan, iostat=ios)
        if (ios /= 0) then
            print *, "Fatal Error: Failed to match variables in [&keisan_jikan]"
            error stop
        end if

        rewind(iunit)
        read(iunit, nml=setsudou_onoff, iostat=ios)
        if (ios /= 0) then
            print *, "Fatal Error: Failed to match variables in [&setsudou_onoff]"
            error stop
        end if

        rewind(iunit)
        read(iunit, nml=physics_parameters, iostat=ios)
        if (ios /= 0) then
            print *, "Fatal Error: Failed to match variables in [&physics_parameters]"
            error stop
        end if

        rewind(iunit)
        read(iunit, nml=syuturyoku_file_namae, iostat=ios)
        if (ios /= 0) then
            print *, "Fatal Error: Failed to match variables in [&syuturyoku_file_namae]"
            error stop
        end if


        

        close(iunit)

        !OFFのときSは使わない。ONのときは正の有限値だけを受け付ける。
        if (use_dtm_density_scale) then
            if (.not. ieee_is_finite(dtm_density_scale_S)) then
                error stop 'Input error: dtm_density_scale_S must be finite.'
            end if
            if (dtm_density_scale_S <= 0.0d0) then
                error stop 'Input error: dtm_density_scale_S must be positive.'
            end if
        end if
        
    !ケプラー要素に格納する。
    Kp6(1)=a_km
    Kp6(2)=rishin_e
    Kp6(3)=i_rad
    Kp6(4)=LargeOmega_rad
    Kp6(5)=small_omega_rad
    Kp6(6)=heikin_M0_rad


        if ( max_nm>max_data_n ) then
            write(*,*) "Error. Too large max_nm=", max_nm
            write(*,*) "Limit is ", max_data_n
            error stop
        end if

    !地球重力の補正項はn>=2。
    if(max_nm<2) error stop 'error stop. max_nm must be >=2.'

    !データ出力の時間間隔がInfty,NaNなら止める。
if (.not. ieee_is_finite(dt_out)) then
    error stop 'Input error: dt_out must be finite.'
end if

    !記録する時間幅は正の値でなくてはならない。
    if(dt_out<=0.0d0) error stop 'error stop. dt_out must be positive.'





    !単位を換算する。アルベド、熱放射のA/m。
    ratio_A_waru_m_km2kg_albedo=Area_to_Mass_albedo_m2kg*henkan_m2_to_km2
    ratio_A_waru_m_km2kg_netsuhousya=Area_to_Mass_netsuhousya_m2kg*henkan_m2_to_km2

    end subroutine read_initial_coditions




!> 20260611運用変更。引数として渡すのはmax_nmではなくmax_data_nにした。
!> 計算で使うPnmの次数の最大値を引数として渡す。max_nmは今はteisuu_EGのパラメーターだけど、
!> 最終的には入力で可変にするため。

subroutine sub_readCnmSnmEGM2008(in_max_n)
       integer, intent(in) :: in_max_n
    real(8) :: Cnm,Snm,temp_sC,temp_sS
    integer :: int_1,int_n,int_m
    character(len=100) :: filename_1
    integer :: iunit

    allocate(keisuu_Cnm_EGM2008(2:in_max_n,0:in_max_n))
    allocate(keisuu_Snm_EGM2008(2:in_max_n,0:in_max_n))
    keisuu_Cnm_EGM2008 = 0.0d0
    keisuu_Snm_EGM2008 = 0.0d0
    
    write(filename_1,'("EGM2008_to2190_TideFree_n_le_200.txt")') 
    open(newunit=iunit,file=filename_1)

    do int_1=1,int_NN
    read(iunit,*) int_n,int_m,Cnm,Snm,temp_sC,temp_sS

    !in_max_nより大きいnでの値は不要。
    if(int_n>in_max_n)then
    exit
    end if

    keisuu_Cnm_EGM2008(int_n,int_m)=Cnm
    keisuu_Snm_EGM2008(int_n,int_m)=Snm
    end do
    close(iunit)

    !write(*,*) "!"
    
end subroutine sub_readCnmSnmEGM2008



end module teisuu_EG

