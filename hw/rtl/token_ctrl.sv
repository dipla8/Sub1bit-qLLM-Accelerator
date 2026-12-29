// O3 + O4 token_ctrl: token_loop (the sequencer) + embed_fetch (the embedding rows), joined on the f_* id stream.
// This is the control unit the board wrapper instantiates; the engines (layers, lm_head) and DDR attach to its ports.
// See token_loop.sv and embed_fetch.sv for the protocol, timing and overhead.
module token_ctrl #(
    parameter int NL   = 28,
    parameter int IDW  = 18,
    parameter int PW   = 16,
    parameter int NGW  = 16,
    parameter int PMAX = 32768,
    parameter int NW   = 64,
    parameter int AW   = 32,
    parameter int BASE = 0
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  start,
    input  logic [PW-1:0]         plen,
    input  logic [NGW-1:0]        max_new,
    input  logic [IDW-1:0]        eos,
    output logic                  busy,
    input  logic                  p_valid,
    output logic                  p_ready,
    input  logic [IDW-1:0]        p_id,
    output logic                  rq_valid,
    input  logic                  rq_ready,
    output logic [AW-1:0]         rq_addr,
    output logic [15:0]           rq_len,
    input  logic                  rd_valid,
    output logic                  rd_ready,
    input  logic [511:0]          rd_data,
    output logic                  x_valid,
    input  logic                  x_ready,
    output logic [511:0]          x_data,
    output logic                  x_last,
    output logic                  l_valid,
    input  logic                  l_ready,
    output logic [((NL > 1) ? $clog2(NL) : 1)-1:0] l_idx,
    output logic [PW-1:0]         l_pos,
    input  logic                  l_done,
    output logic                  h_valid,
    input  logic                  h_ready,
    output logic [PW-1:0]         h_pos,
    input  logic                  hr_valid,
    output logic                  hr_ready,
    input  logic [IDW-1:0]        hr_id,
    output logic                  o_valid,
    input  logic                  o_ready,
    output logic [IDW-1:0]        o_id,
    output logic                  o_last
);
    logic           f_valid, f_ready;
    logic [IDW-1:0] f_id;

    token_loop #(.NL(NL), .IDW(IDW), .PW(PW), .NGW(NGW), .PMAX(PMAX)) u_loop (
        .clk, .rst_n, .start, .plen, .max_new, .eos, .busy, .p_valid, .p_ready, .p_id,
        .f_valid, .f_ready, .f_id, .l_valid, .l_ready, .l_idx, .l_pos, .l_done,
        .h_valid, .h_ready, .h_pos, .hr_valid, .hr_ready, .hr_id, .o_valid, .o_ready, .o_id, .o_last
    );
    embed_fetch #(.NW(NW), .IDW(IDW), .AW(AW), .BASE(BASE)) u_emb (
        .clk, .rst_n, .f_valid, .f_ready, .f_id, .rq_valid, .rq_ready, .rq_addr, .rq_len,
        .rd_valid, .rd_ready, .rd_data, .x_valid, .x_ready, .x_data, .x_last
    );
endmodule
