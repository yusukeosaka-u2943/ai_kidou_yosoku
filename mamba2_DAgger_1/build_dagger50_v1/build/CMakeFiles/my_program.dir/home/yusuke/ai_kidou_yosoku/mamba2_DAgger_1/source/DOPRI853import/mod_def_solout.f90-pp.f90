# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/DOPRI853import/mod_def_solout.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/DOPRI853import/mod_def_solout.f90"
!> subroutines.f90を分離。こっちはsoloutの方。
!> soloutのサブルーチンだけを含む.f90ファイル。
!> soloutは、希望の時刻での結果を書き出すための制御サブルーチン。補完計算もする。
!> subroutines.f90の説明→test2_DOPRI853_fileout.f90のサブルーチンを別ファイルにする。
!> そのうち、これは微分方程式の定義とサブルーチンsoloutの部分。
module def_solout

    implicit none

contains
!> これは、コールバック関数の一つ。なので引数の並びは勝手に変えてはいけない。
!> yを自分が使っていないのはたまたま。
    subroutine solout(me, nr, xold, x, y, irtrn, xout)
        use dop853_module, only: dop853_class, wp => dop853_wp
        use global_data_DOPRI853  ! これで t_out_next が使えるようになる
        use henkan_rv_kp6, only : kansei_to_kp6!rvからkp6変換のkansei_to_kp6を使うため。

        !データ書き出し時間間隔もteisuu_EGに移動。
        use teisuu_EG, only : number_outtext,a_km_WGS84_ITRFTT,number_outtext_force,&
        &dt_out



        !力の大きさを比較するためのデバッグ用の変数。
        use teisuu_EG, only : taihi_kasokudo_chikyuu_jyuuryoku_kms2,taihi_kasokudo_air_kms2,&
        &taihi_kasokudo_Stars_kms2,taihi_kasokudo_taiyoufukusya_kms2,&
        &taihi_kasokudo_albedo_kms2,taihi_kasokudo_netsuhousya_kms2,&
        &taihi_kasokudo_ippansoutairon_kms2,taihi_kasokudo_main_jyuuryoku_kms2
        !力の大きさを計算するために特定の時刻で呼び出す。力の瞬間値を得るため。
        use def_force_dxdt_GCRF_TCG, only : rhs_GCRF_TCG



        class(dop853_class), intent(inout) :: me
        integer, intent(in) :: nr
        real(wp), intent(in) :: xold, x, y(:)
        integer, intent(inout) :: irtrn
        real(wp), intent(out) :: xout
        
        ! 内部変数（t_out_nextはglobal_dataから引き継いでいるので宣言不要）
        real(wp) :: y_interp(int_num_rv)
        integer :: i
        
        !ケプラー要素。
        real(8) :: temp_kp6(1:6)
        real(8) :: kinten_koudo_km


        !記録用にdxdtを一度呼び出すときの戻り値。使わない。
        real(8) :: dxdt_temp(1:6)



        ! 常に 0.0 をセット（このソルバーの仕様上の作法）
        xout = 0.0_wp

        ! --- [重要] 無限ループ防止ガード ---
        ! 積分が始まっていない、またはステップが進んでいない場合は何もしない
        if (abs(x - xold) < 1.0e-14_wp) return

        ! --- 出力判定ループ ---
        ! (t_out_next - x) * (x - xold) <= 0.0 は、
        ! 「出力予定時刻が、現在のステップ [xold, x] の中、あるいは通過済み」を意味する
        do while ((t_out_next - x) * (x - xold) <= 0.0_wp)
            
            ! 補間実行：(成分番号, 時刻)
            do i = 1, int_num_rv
                y_interp(i) = me%contd8(i, t_out_next)
            end do
            
            ! ファイルへ書き出し
            !write(*,*) t_out_next, "!"
            !write(100, '(F0.5, 2(1X, F15.10))') t_out_next, y_interp(1), y_interp(2)
            call kansei_to_kp6(y_interp(1:6), temp_kp6)
            
            !近点高度の計算。
            kinten_koudo_km=temp_kp6(1)*(1.0d0-temp_kp6(2))-a_km_WGS84_ITRFTT
            write(number_outtext, '(14es25.16e3)') t_out_next, y_interp(1:6),temp_kp6(1:6), kinten_koudo_km
           

            !主要項と各摂動の加速度の大きさを記録する。
            !ここで、摂動の瞬間値を再計算する。rhs_GCRF_TCG(me, TCG_keika_sec, val_rv_GCRFTCG, dxdt)
            !dxdt_temp(1:6)は不要。時刻の瞬間値はt_out_nextである。
            call rhs_GCRF_TCG(me, t_out_next, y_interp(1:6), dxdt_temp)
            !これで退避変数に値が格納されたので、それを記録する。
            write(number_outtext_force, '(9es25.16e3)') t_out_next, taihi_kasokudo_main_jyuuryoku_kms2,&
                & taihi_kasokudo_chikyuu_jyuuryoku_kms2,taihi_kasokudo_air_kms2,&
                &taihi_kasokudo_Stars_kms2,taihi_kasokudo_taiyoufukusya_kms2,&
                &taihi_kasokudo_albedo_kms2,taihi_kasokudo_netsuhousya_kms2,&
                &taihi_kasokudo_ippansoutairon_kms2

            ! 次の出力時刻へ更新（global_data側の変数が書き換わる）
            t_out_next = t_out_next + dt_out
            
            ! 安全装置：t_endを超えたらループを強制脱出
            if (t_out_next > keisan_kikan_sec_TCG + 1.0e-10_wp) exit
           
        end do

        ! 経過時間が設定したtime_calc_endを超えたら、ソルバーに「計算終了」を伝える
        if (t_out_next > keisan_kikan_sec_TCG) irtrn = -1 

    end subroutine solout
end module def_solout
