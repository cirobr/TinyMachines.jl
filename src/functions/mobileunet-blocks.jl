# up convolutions
function CT4(ch_in::Int, ch_out::Int, activation::Function=identity)
    return ConvTranspose((4,4), ch_in=>ch_out, activation; stride=2, pad=SamePad(), init=kaiming_normal())
end

function CT4BN(ch_in::Int, ch_out::Int, activation::Function=identity)
    return Chain(
        ConvTranspose((4,4), ch_in=>ch_out; stride=2, pad=SamePad(), init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
    )
end
