Mix.install([
  {:axon, "~> 0.9"},
  {:exla, "~> 1.0"},
  {:nx, "~> 1.0"},
  {:scidata, "~> 0.1"}
])

defmodule MnistDenoising do
  require Axon
  import Nx.Defn

  @noise_factor 0.4
  @batch_size 32
  @epochs 25
  @image_channels 1
  @image_side_pixels 28
  @channel_value_max 255

  def run do
    {images, _} = Scidata.MNIST.download()

    {train_images, test_images} = transform_images(images)
    noisy_train_images = Stream.map(train_images, &add_noise/1)
    noisy_test_images = Stream.map(test_images, &add_noise/1)
    train_data = Stream.zip(train_images, noisy_train_images)

    # Display normal versus noisy image
    train_images |> Enum.take(1) |> hd() |> display_image()
    noisy_train_images |> Enum.take(1) |> hd() |> display_image()

    # Train with noisy images as input and train images as targets
    model = build_model({nil, @image_channels, @image_side_pixels, @image_side_pixels})

    %Axon.Loop.State{step_state: %{model_state: model_state}} =
      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :adam)
      |> Axon.Loop.run(train_data, %{}, epochs: @epochs, compiler: EXLA)

    # Predict on batches of test images
    test = noisy_test_images |> Enum.take(1) |> hd()
    preds = Axon.predict(model, model_state, test, compiler: EXLA)

    IO.write("\n\nNoisy Image\n\n")
    test |> display_image()
    IO.write("\n\nDenoised Prediction\n\n")
    preds |> display_image()
  end

  defp transform_images({bin, type, shape}) do
    bin
    |> Nx.from_binary(type)
    |> Nx.reshape({elem(shape, 0), @image_side_pixels, @image_side_pixels, @image_channels})
    |> Nx.divide(@channel_value_max)
    |> Nx.to_batched(@batch_size)
    |> Enum.to_list()
    # Test split
    |> Enum.split(1750)
  end

  defp add_noise(images) do
    add_noise(images, Nx.Random.key(System.unique_integer([:positive])))
  end

  defnp add_noise(images, key) do
    {noise, _key} = Nx.Random.normal(key, shape: Nx.shape(images))

    @noise_factor
    |> Nx.multiply(noise)
    |> Nx.add(images)
    |> Nx.clip(0.0, 1.0)
  end

  defp display_image(images) do
    images
    |> Nx.slice_along_axis(0, 1)
    |> Nx.reshape({@image_side_pixels, @image_side_pixels, @image_channels})
    |> Nx.to_heatmap()
    |> IO.inspect()
  end

  defp build_model(input_shape) do
    input_shape
    |> encoder()
    |> decoder()
  end

  defp encoder(input_shape) do
    Axon.input("input", shape: input_shape)
    |> Axon.conv(32, kernel_size: {3, 3}, padding: :same, activation: :relu)
    |> Axon.max_pool(kernel_size: {2, 2}, padding: :same)
    |> Axon.conv(32, kernel_size: {3, 3}, padding: :same, activation: :relu)
    |> Axon.max_pool(kernel_size: {2, 2}, padding: :same)
  end

  defp decoder(input) do
    input
    |> Axon.conv_transpose(32,
      kernel_size: {3, 3},
      strides: [2, 2],
      activation: :relu,
      padding: :same
    )
    |> Axon.conv_transpose(32,
      kernel_size: {3, 3},
      strides: [2, 2],
      activation: :relu,
      padding: :same
    )
    |> Axon.conv(1, kernel_size: {3, 3}, activation: :sigmoid, padding: :same)
  end
end

MnistDenoising.run()
