# ESP downsampling
struct DownSampler
    c1::Conv
    d1::Conv
    d2::Conv
    d4::Conv
    d8::Conv
    d16::Conv
    bn::BatchNorm
    act::Any
end
@layer DownSampler # all trainable

function DownSampler(ch_in::Int, ch_out::Int; activation = identity)
    if ch_out < 5   # fallback channels
        # c1  = Conv3(ch_in, ch_out; stride=2)
        c1 = Conv((3,3), ch_in=>ch_out; stride=2, pad=SamePad(), init=kaiming_normal())
        act = (activation == "prelu" ? PReLU(ch_out) : activation)
        return Chain(c1, BatchNorm(ch_out), act)
    end
    
    n  = ch_out ÷ 5
    n1 = ch_out - 4 * n
    
    # c1  = Conv3(ch_in, n; stride=2)          # strided 3x3 reducer (no pointwise)
    c1 = Conv((3,3), ch_in=>n; stride=2, pad=SamePad(), init=kaiming_normal())
    # d1  = DilatedConv3(n, n1; dilation=1)
    d1  = Conv((3,3), n=>n1; pad=SamePad(), init=kaiming_normal())
    d2  = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=2)
    d4  = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=4)
    d8  = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=8)
    d16 = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=16)
    bn  = BatchNorm(ch_out)
    act = (activation == "prelu" ? PReLU(ch_out) : activation)

    return DownSampler(c1, d1, d2, d4, d8, d16, bn, act)
end

function (m::DownSampler)(x::AbstractArray)
    output1 = m.c1(x)
    d1  = m.d1(output1)
    d2  = m.d2(output1)
    d4  = m.d4(output1)
    d8  = m.d8(output1)
    d16 = m.d16(output1)

    add1 = d2
    add2 = add1 + d4
    add3 = add2 + d8
    add4 = add3 + d16

    combine = cat(d1, add1, add2, add3, add4; dims=3)
    output = m.bn(combine)
    output = m.act(output)
    return output
end



# ESP module
# Used with add=true for encoder repeats, add=false in decoder.
struct ESPModule
    c1::Conv
    d1::Conv
    d2::Conv
    d4::Conv
    d8::Conv
    d16::Conv
    bn::BatchNorm
    act::Any
    add::Bool
end
@layer ESPModule trainable=(c1,d1,d2,d4,d8,d16,bn,act)

function ESPModule(ch_in::Int, ch_out::Int; add::Bool = true, activation = identity)
    if ch_out < 5   # fallback channels
        # c   = Conv1(ch_in, ch_out)
        c  = Conv((1,1), ch_in=>ch_out; init=kaiming_normal())
        # d   = Conv3(ch_out, ch_out)
        d   = Conv((3,3), ch_out=>ch_out; pad=SamePad(), init=kaiming_normal())
        bn  = BatchNorm(ch_out)
        act = (activation == "prelu" ? PReLU(ch_out) : activation)
        return Chain(c, d, bn, act)
    end

    n  = ch_out ÷ 5
    n1 = ch_out - 4 * n
    
    # c1  = Conv1(ch_in, n)
    c1  = Conv((1,1), ch_in=>n; init=kaiming_normal())
    d1  = Conv((3,3), n=>n1; pad=SamePad(), init=kaiming_normal())
    d2  = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=2)
    d4  = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=4)
    d8  = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=8)
    d16 = Conv((3,3), n=>n;  pad=SamePad(), init=kaiming_normal(), dilation=16)
    bn  = BatchNorm(ch_out)
    act = (activation == "prelu" ? PReLU(ch_out) : activation)
    
    return ESPModule(c1, d1, d2, d4, d8, d16, bn, act, add)
end

function (m::ESPModule)(x::AbstractArray)
    output1 = m.c1(x)
    d1  = m.d1(output1)
    d2  = m.d2(output1)
    d4  = m.d4(output1)
    d8  = m.d8(output1)
    d16 = m.d16(output1)

    add1 = d2
    add2 = add1 + d4
    add3 = add2 + d8
    add4 = add3 + d16

    combine = cat(d1, add1, add2, add3, add4; dims=3)

    if m.add
        combine = x + combine
    end

    output = m.bn(combine)
    output = m.act(output)
    return output
end
