# inverted bottleneck residual block
function BRBlock(
    ch_in::Int, ch_out::Int,   # input/output channels
    activation::Function;      # activation function
    stride::Int,               # stride
    t::Int                     # internal channel expansion factor
)
    ch_exp = ch_in * t

    return Chain(
        # Conv1(ch_in, ch_exp),
        Conv((1,1), ch_in=>ch_exp; init=kaiming_normal(), bias=false),
        BatchNorm(ch_exp, activation), # bias=false in prior conv
        DepthwiseConv((3,3), ch_exp=>ch_exp; stride=stride, pad=SamePad(), init=kaiming_normal(), bias=false),
        BatchNorm(ch_exp, activation), # bias=false in prior conv
        # Conv1(ch_exp, ch_out)
        Conv((1,1), ch_exp=>ch_out; init=kaiming_normal()),
    )
end


# irblock stride 1
function IRBlock1(
    ch_in::Int, ch_out::Int,   # input/output channels
    activation::Function;      # activation function
    t::Int                     # BRBlock internal channel expansion factor
)
    skipconn = ch_in == ch_out ? identity : Conv((1,1), ch_in=>ch_out; init=kaiming_normal())
    return Parallel(
        +,
        BRBlock(ch_in, ch_out, activation; stride=1, t=t),
        skipconn
    )
end


# irblock stride 2
function IRBlock2(
    ch_in::Int, ch_out::Int,   # input/output channels
    activation::Function;      # activation function
    t::Int                     # BRBlock internal channel expansion factor
)
    return BRBlock(ch_in, ch_out, activation; stride=2, t=t)
end
