"""
Aim: Build and train a simple Generative Adversarial Network (GAN) with a generator
and discriminator to synthesize 1-D Gaussian samples.
"""

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import Input, Sequential
from tensorflow.keras.layers import Dense


LATENT_DIM = 5
EPOCHS = 1000
BATCH_SIZE = 32


def generate_real_data(n: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.normal(0.0, 1.0, size=(n, 1))
    y = np.ones((n, 1))
    return X, y


def build_generator() -> Sequential:
    return Sequential(
        [
            Input(shape=(LATENT_DIM,)),
            Dense(16, activation="relu"),
            Dense(1, activation="linear"),
        ]
    )


def build_discriminator() -> Sequential:
    model = Sequential(
        [
            Input(shape=(1,)),
            Dense(16, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    np.random.seed(42)

    generator = build_generator()
    discriminator = build_discriminator()

    discriminator.trainable = False
    gan = Sequential([generator, discriminator])
    gan.compile(optimizer="adam", loss="binary_crossentropy")

    for epoch in range(EPOCHS):
        X_real, y_real = generate_real_data(BATCH_SIZE // 2)
        noise = np.random.randn(BATCH_SIZE // 2, LATENT_DIM)
        X_fake = generator.predict(noise, verbose=0)
        y_fake = np.zeros((BATCH_SIZE // 2, 1))

        X_d = np.vstack([X_real, X_fake])
        y_d = np.vstack([y_real, y_fake])

        discriminator.trainable = True
        d_loss, d_acc = discriminator.train_on_batch(X_d, y_d)
        discriminator.trainable = False

        g_loss = gan.train_on_batch(
            np.random.randn(BATCH_SIZE, LATENT_DIM),
            np.ones((BATCH_SIZE, 1)),
        )

        if (epoch + 1) % 200 == 0:
            print(f"Epoch {epoch + 1:4d}/{EPOCHS} | D loss: {d_loss:.3f} | D acc: {d_acc:.2f} | G loss: {float(g_loss):.3f}")

    fake = generator.predict(np.random.randn(1000, LATENT_DIM), verbose=0)
    real = np.random.normal(0.0, 1.0, size=(1000, 1))
    print(f"\nGenerated -> mean: {fake.mean():.3f}, std: {fake.std():.3f}")
    print(f"Real      -> mean: {real.mean():.3f}, std: {real.std():.3f}")

    plt.figure(figsize=(8, 5))
    plt.hist(fake, bins=30, alpha=0.7, label="Generated")
    plt.hist(real, bins=30, alpha=0.7, label="Real")
    plt.title(f"GAN Generated vs Real Distribution (Epoch {EPOCHS})")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
