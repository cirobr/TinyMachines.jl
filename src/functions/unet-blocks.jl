# convolution + batch normalization
function CB(ch_in::Int, ch_out::Int, activation::Function=identity)
    return Chain(
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
    )
end


# maxpooling + convolution + batch normalization
function MCB(ch_in::Int, ch_out::Int, activation::Function=identity)
    return Chain(
        MaxPool((2,2); stride=2),
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
    )
end


# up sampling + convolution
function UCB(ch_in::Int, ch_out::Int, activation::Function=identity)
    return Chain(
        Upsample(:bilinear, scale = 2),
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
    )
end