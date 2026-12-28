# convolution + batch normalization
function CB(ch_in::Int, ch_out::Int, activation::Function=identity)
    return Chain(
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal()),
        BatchNorm(ch_out, activation),
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal()),
        BatchNorm(ch_out, activation),
    )
end


# maxpooling + convolution + batch normalization
function MCB(ch_in::Int, ch_out::Int, activation::Function=identity)
    return Chain(
        MaxPool((2,2); stride=2),
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal()),
        BatchNorm(ch_out, activation),
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal()),
        BatchNorm(ch_out, activation),
    )
end


# up sampling + convolution
function UCB(ch_in::Int, ch_out::Int, activation::Function=identity)
    return Chain(
        Upsample(:bilinear, scale = 2),
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal()),
        BatchNorm(ch_out, activation),
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal()),
        BatchNorm(ch_out, activation),
    )
end