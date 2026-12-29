#!/usr/bin/env bash
# Mutation check ("do the tests have teeth?"): plant one known bug at a time in a scratch copy of the RTL
# and confirm the cocotb tests FAIL. Every mutant here passes lint, so only the tests can catch it.
# Run inside WSL:  bash /mnt/c/Users/konst/OneDrive/Desktop/extreme_quant/hw/tb/mutants.sh
set -uo pipefail
HW=/mnt/c/Users/konst/OneDrive/Desktop/extreme_quant/hw
LOGS=~/hwbuild/logs/mutants
mkdir -p "$LOGS"
source ~/venvs/hw/bin/activate
bad=0

mutant() {  # name, tb dir, make args, rtl file, sed expression, what the bug is
    local name=$1 dir=$2 args=$3 file=$4 expr=$5 what=$6
    local m=~/hwbuild/mut/$name
    rm -rf "$m"; mkdir -p "$m"; cp "$HW"/rtl/*.sv "$m"/
    sed -i "$expr" "$m/$file"
    if cmp -s "$HW/rtl/$file" "$m/$file"; then echo "BAD MUTANT $name: the sed changed nothing"; bad=1; return; fi
    make -C "$HW/tb/$dir" $args RTL="$m" SIM_BUILD=~/hwbuild/mut_build/$name >"$LOGS/$name.log" 2>&1
    local summary
    summary=$(grep -E "TESTS=[0-9]+ PASS=[0-9]+ FAIL=[0-9]+" "$LOGS/$name.log" | tail -1 | sed 's/[* ]\+/ /g' | cut -d' ' -f2-5)
    if [ -z "$summary" ] && grep -q "Assertion failed" "$LOGS/$name.log"; then
        echo "CAUGHT     $name ($what): RTL assertion stopped the sim: $(grep -o 'Assertion failed.*' "$LOGS/$name.log" | head -1)"
    elif [ -z "$summary" ]; then echo "BUILD ERR  $name ($what): not a useful mutant"; bad=1
    elif echo "$summary" | grep -q "FAIL=0"; then echo "MISSED     $name ($what): $summary"; bad=1
    else echo "CAUGHT     $name ($what): $summary"; fi
}

A=sign_addtree; S=sign_accum
mutant u1_negate_ones   $A FMT=F16 sign_addtree.sv 's/? -s_x\[l\*XW +: XW\]/? ~s_x[l*XW +: XW]/'                 "negate = one's complement"
mutant u1_tree_dup      $A FMT=F8X addtree_pipe.sv 's/lv\[L-1\]\.s\[2\*i+1\]/lv[L-1].s[2*i]/'                      "tree adds one input twice"
mutant u1_shift_skew    $A FMT=F8X sign_addtree.sv 's/<<< sh_d\[LG1\]/<<< sh_d[LG1-1]/'                            "group shift one beat early"
mutant u1_first_never   $A FMT=F16 sign_addtree.sv "s/first <= lpipe\[PL-1\];/first <= 1'b0;/"                     "row accumulator never restarts"
mutant u1_credit_off    $A FMT=F16 sign_addtree.sv "s/< CW'(FIFO_DEPTH);/<= CW'(FIFO_DEPTH);/"                     "z FIFO credit off by one"
mutant fifo_valid_late  $A FMT=F16 sync_fifo.sv    "s/assign m_valid = count != '0;/assign m_valid = count > CW'(1);/" "FIFO hides its last word"
mutant u2_clear_wrong   $S NW=2    sign_accum.sv   's/gf <= s_first;/gf <= s_first \&\& s_last;/'                "first column doesn't clear"
mutant u2_neg_ones      $S NW=2    sign_accum.sv   "s/gn <= -ACCW'(s_z);/gn <= ~ACCW'(s_z);/"                  "-z = one's complement"
mutant u2_rd_stuck      $S NW=4    sign_accum.sv   "s/rd_nxt = rd_w + WW'(1);/rd_nxt = rd_w;/"                       "read-out repeats word 0"
mutant u2_end_early     $S NW=4    sign_accum.sv   "s/end1 <= s_last \&\& (w_in == s_wlast);/end1 <= s_last \&\& (w_in == WW'(0));/" "read-out starts a column early"
mutant u2_wlast_fixed   $S NW=4    sign_accum.sv   "s/rdl       <= wl1;/rdl       <= WW'(NW - 1);/"             "runtime word count ignored"
mutant u3a_len_fixed    in_quant FMT=F16 in_quant.sv "s/assign nlast_in = ((nin == '0) ? BW'(s_nb) : nbv) - BW'(1);/assign nlast_in = BW'(NB) - BW'(1);/" "runtime vector length ignored"
K=stream_topk; V=v4_lmhead; AH=attn_head; TC=token_ctrl
mutant o1_tie_order     $K  K=64     stream_topk.sv 's/s_idx < ix\[i\]/s_idx > ix[i]/'                               "ties keep the higher index"
mutant o2_tie_order     $V  ""       exact_max.sv   's/(ca3 == cb3 \&\& xi < m_idx)/(ca3 == cb3 \&\& xi > m_idx)/'             "exact rescore tie -> higher index"
mutant o2_best_sticks   $V  ""       exact_max.sv   "s/bvalid <= !xl;/bvalid <= 1'b1;/"                              "argmax not reset between tokens"
mutant l4_shift_logical $AH "KW=8 TESTCASE=full_rate_latency,random_backpressure" attn_head.sv   's/old >>> sa/old >> sa/' "acc rescale shifts in zeros"
mutant l4_score_noclear $AH "KW=8 TESTCASE=full_rate_latency,random_backpressure" attn_head.sv   "s/(kfirst ? '0 : kacc\[g\])/kacc[g]/"                           "q.k accumulates across tokens"
mutant l4_exp_trunc     $AH "KW=8 TESTCASE=exp2_table,full_rate_latency" attn_head.sv   's/ + 0\.5));/));/'                                              "2^-f table truncated, not rounded"
mutant o3_row_addr      $TC NL=4     embed_fetch.sv "s/AW'(f_id) \* AW'(NW)/AW'(f_id) * AW'(NW - 1)/"                "wrong embedding row address"
mutant o3_credit_leak   $TC NL=4     embed_fetch.sv "s/- CW'(rd_valid)/- CW'(1'b0)/"                                 "in-flight count never drains"
mutant o4_extra_token   $TC NL=4     token_loop.sv  "s/gen + NGW'(1) == maxn_r/gen == maxn_r/"                        "one token past max_new"
mutant o4_overwrite     $TC NL=4     token_loop.sv  "s/assign hr_ready = st == HWAIT \&\& !o_valid;/assign hr_ready = st == HWAIT;/" "new id overwrites an unread one"
RN=rmsnorm; EB=ew_bf16; KC=kv_cache; DM=ddr_model
mutant l1_sum_align     $RN N=128   rmsnorm.sv     "s/? sq\[i\] >> {dE\[i\]\[3:0\], 1'b0}/? sq[i] >> dE[i][3:0]/" "squares aligned by the exponent difference, not twice it"
mutant l1_isqrt_product $RN N=128   rmsnorm.sv     "s/W    <= (W << 1) + /W    <= (W << 1) - /"                "square-root recurrence loses the product"
mutant l2_cos_sign      rope ""      rope.sv        "s/a2\[15\] ^ c2\[15\]/a2[15]/"                                 "sign of x*cos ignores cos"
mutant l3_butterfly     fwht ""      fwht.sv        "s/YW\] = a - b;/YW] = b - a;/"                                    "butterfly difference reversed"
mutant l5_sigma_neg     $EB OP=1     ew_bf16.sv     "s/sig7  <= sg\[6\] ? (SGB+1)'(1 << SGB) - sp6 : sp6;/sig7  <= sp6;/" "sigma(-g) = sigma(g)"
mutant l5_sum_sign      $EB OP=0     bf16_pkg.sv    "s/o.sh = swp ? s2 : s1;/o.sh = s1;/"                             "sum takes the first operand's sign"
mutant l6_ez_early      slice_reduce "" slice_reduce.sv "s/e2 <= e1;/e2 <= fe[0];/"                                       "e_z one beat ahead of its sum"
mutant l6_credit        slice_reduce "" slice_reduce.sv "s/ \&\& used != SCW'(SFD);/;/"                                 "a slice sends without credit"
mutant l6_ready_early   slice_reduce "" slice_reduce.sv "s/assign s_ready\[s\] = issue \&\& last;/assign s_ready[s] = issue \&\& c == CBW'(NBW - 2);/" "word released one beat early"
mutant l6_sum_slice     slice_reduce "" slice_reduce.sv "s/signed(fy\[3\]/signed(fy[2]/"                                "slice 3 left out of the sum"
mutant m1_latency       $DM ""       ddr_model.sv   "s/now + 32'(LAT)/now + 32'(LAT - 1)/"                            "read latency one short"
mutant m1_rr_stuck      $DM ""       ddr_model.sv   "s/rr          <= PW'((p + 1) % NR);/rr          <= rr;/"        "arbiter always favours port 0"
mutant m1_strobe        $DM ""       ddr_model.sv   "s/if (wr_strb\[b\]) mem/if (1'b1) mem/"                          "byte strobes ignored"
mutant m2_wrap          $DM ""       weight_streamer.sv "s/== 32'(lim)) ? '0 : off/== 32'(lim)) ? NW'(1) : off/"           "blob wraps to word 1"
mutant m2_oc_phase      $DM "OCN=7"  weight_streamer.sv "s/sel <= 32'(ph) == OCN - 2;/sel <= 32'(ph) == OCN - 3;/" "on-chip word merged one place early"
mutant m2_oc_wrap       $DM "OCN=7"  weight_streamer.sv "s/if (32'(pos) == NWORDS - 1) begin/if (1'b0) begin/"  "on-chip pattern doesn't restart with the blob"
mutant m2_oc_reload     $DM "OCN=7"  weight_streamer.sv "s/lleft <= oc_load ? NW'(NOC) : '0;/lleft <= NW'(NOC);/" "on-chip words taken again without a load"
mutant o2_ch_order      $V  ""       lm_head.sv     "s/.s_last(sel == CW'(NCH - 1))/.s_last(sel == CW'(NCH - 2))/" "last channel's winner left out"
mutant o2_ch_id         $V  ""       v4_lmhead.sv   "s/pidx + IW'(STEP);/pidx + IW'(STEP - 1);/"                          "row ids of the channel not interleaved"
mutant o5_share_order   rd_share ""  rd_share.sv    "s/if (s_rq_valid\[i\]) pick = SW'(i);/if (s_rq_valid[i] \&\& !m_rq_valid) pick = SW'(i);/" "waiting request credited to reader 0"
mutant o5_share_len     rd_share ""  rd_share.sv    "s/assign last       = wi == hlen - 16'd1;/assign last       = wi == hlen;/" "one word too many per request"
mutant o5_last_group    lm_fetch ""  lm_pstream.sv  "s/localparam int GWL = .*;/localparam int GWL = GW;/"             "short last group read as a full one"
mutant l4kv_scale_lane  $KC ""       kv_cache.sv    "s/((tw >= 2'd2) ? 16 : 0)/((tw >= 2'd1) ? 16 : 0)/"             "K1 word gets the V scale"
mutant l4kv_block       $KC ""       kv_cache.sv    "s/(bi == 7'd64) ? '0 : bi + 7'd1/(bi == 7'd63) ? '0 : bi + 7'd1/" "block length 64, not 65"
mutant l4kv_strobe      $KC ""       kv_cache.sv    "s/(64'hF << (4 \* 32'(r16)))/((64'hFF << (4 * 32'(r16))) >> 4)/" "scale write clobbers the previous token's scales"
mutant l7_bank_early    buf_reader ""   bram_sdp.sv    "s/q  <= q2\[s2\];/q  <= q2[s1];/"                               "bank mux one cycle early"
mutant l7_bank_size     buf_reader ""   bram_sdp.sv    "s/if (we \&\& 32'(wa) >> LB == b)/if (we)/"                     "a write goes to every bank"
mutant l7_reader_credit buf_reader ""   buf_reader.sv  "s/(32'(fcnt) + \$countones(v)) < FD/32'(fcnt) < FD/"           "reads under way not counted"
mutant l7_reader_last   buf_reader ""   buf_reader.sv  "s/left == 16'd1}/left == 16'd2}/"                           "last flag one word early"
mutant l7_qknorm_swap   decoder_layer TESTCASE=layers_from_empty_cache decoder_layer.sv "s/(ob < 10'd64) ? 0 : 4/(ob < 10'd64) ? 4 : 0/" "q heads get the k_norm weights"
mutant o5_rope_row      accel ""     rope_fetch.sv  "s/BASE + 4 \* 32'(p)/BASE + 4 * 32'(p) + 4/"                       "RoPE row of the next position"
mutant o5_tag_pop       lm_fetch ""  lm_rfetch.sv   "s/wi == 6'd32), .m_data(r_idx)/wi == 6'd0), .m_data(r_idx)/"     "candidate index popped at the scale word"
mutant b1_4k_cross      kernel ""    axi_bridge.sv  "s/< 64 - 32'(cur_a\[p\]\[5:0\])) ? 7'(cur_n\[p\]) : 7'(64 - 32'(cur_a\[p\]\[5:0\]))/< 64) ? 7'(cur_n[p]) : 7'd64/" "bursts cross 4 KB pages"
mutant b1_done_early    kernel ""    accel_axi.sv   "s/K_FIN: if (!ow_v \&\& wr_quiet \&\& !c_busy)/K_FIN: if (!c_busy)/" "ap_done before the writes are acknowledged"
exit $bad
