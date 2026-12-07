"""Keras models of the project.

- build_cnn      : CNN trained from scratch (model 1), "plain" or "residual" version
- build_resnet50 : ResNet50 pre-trained on ImageNet (transfer learning, model 2)

Both models take 1-channel images in [0, 1] and start with the augmentation block,
like in Lab 4: these layers are only active during training.
"""
from tensorflow import keras
from tensorflow.keras import layers

N_CLASSES = 4


def augmentation_block(kind):
    """kind = "flip" (horizontal flip only), "strong" (flip + geometry + intensity + noise) or "none"."""
    if kind == "none":
        return None
    if kind == "flip":
        return keras.Sequential([layers.RandomFlip("horizontal")], name="augmentation")
    if kind == "strong":
        # fill_mode="constant": the borders added by rotation / zoom are black, like the scanner background
        return keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(15 / 360, fill_mode="constant"),  # +/- 15 degrees (as a fraction of a turn)
            layers.RandomZoom(0.15, fill_mode="constant"),  # zoom between 0.85 and 1.15
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),  # shift up to 8 % of the image
            layers.RandomContrast(0.2),  # contrast multiplied by 0.8 to 1.2
            layers.RandomBrightness(0.1, value_range=(0, 1)),  # brightness +/- 0.1
            layers.GaussianNoise(0.02),  # a bit of noise
        ], name="augmentation")
    raise ValueError(f"unknown augmentation: {kind}")


def plain_block(x, filters):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool (the baseline block)."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_uniform")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return layers.MaxPooling2D(2)(x)


def residual_block(x, filters, drop2d):
    """Two convolutions + shortcut (like the mini-ResNet of Lab 4), then MaxPool.

    The shortcut adds the input of the block to its output: the gradient goes straight through the addition,
    which makes it possible to train a deeper network.
    """
    shortcut = x
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_uniform")(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.SpatialDropout2D(drop2d)(y)  # switches off whole feature maps
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_uniform")(y)
    y = layers.BatchNormalization()(y)
    if x.shape[-1] != filters:  # different number of channels: a 1x1 conv adapts the shortcut
        shortcut = layers.Conv2D(filters, 1, use_bias=False, kernel_initializer="he_uniform")(x)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([y, shortcut])
    x = layers.Activation("relu")(x)
    return layers.MaxPooling2D(2)(x)


def build_cnn(img_size, block="plain", widths=(32, 64, 128, 256), dropout=0.3, drop2d=0.0, augment="flip"):
    """CNN from scratch.

    block="plain"    : 4 Conv-BN-ReLU-MaxPool blocks (baseline)
    block="residual" : one input conv then residual blocks (notebook 04)
    """
    inputs = keras.Input(shape=(img_size, img_size, 1))
    x = inputs
    aug = augmentation_block(augment)
    if aug is not None:
        x = aug(x)
    x = layers.Rescaling(2.0, offset=-1.0)(x)  # [0, 1] -> [-1, 1]

    if block == "plain":
        for f in widths:
            x = plain_block(x, f)
    elif block == "residual":
        x = layers.Conv2D(widths[0], 3, padding="same", use_bias=False, kernel_initializer="he_uniform")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        for f in widths:
            x = residual_block(x, f, drop2d)
    else:
        raise ValueError(f"unknown block: {block}")

    x = layers.GlobalAveragePooling2D()(x)  # one value per feature map
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=f"cnn_{block}")


def build_resnet50(img_size, dropout=0.3, augment="strong", freeze_base=False, pretrained=True):
    """ResNet50 pre-trained on ImageNet, with a new 4-class head.

    freeze_base=True : the ImageNet weights do not move, only the head is trained.
    pretrained=False : same network with random weights (to measure what the pre-training brings).
    """
    base = keras.applications.ResNet50(include_top=False, weights="imagenet" if pretrained else None,
                                       input_shape=(img_size, img_size, 3), pooling="avg")
    base.trainable = not freeze_base

    inputs = keras.Input(shape=(img_size, img_size, 1))
    x = inputs
    aug = augmentation_block(augment)
    if aug is not None:
        x = aug(x)
    # ResNet50 was trained on 0-255 color images minus the ImageNet mean of each channel
    # (this is what keras.applications.resnet50.preprocess_input does). Our images are grayscale:
    # we copy the channel 3 times.
    x = layers.Rescaling(255.0)(x)
    x = layers.Concatenate()([x, x, x])
    x = layers.Normalization(mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0])(x)
    # training=False: the BatchNorm layers of ResNet keep their ImageNet statistics, even when we
    # retrain the weights (advice from the Keras transfer learning guide).
    # Without pre-training there are no statistics to keep: the BatchNorm layers work as usual.
    x = base(x, training=False) if pretrained else base(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="resnet50_transfer")
