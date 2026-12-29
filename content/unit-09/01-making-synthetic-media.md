# How synthetic media is made

Synthetic media is image, video or audio content produced or altered by machine learning so that it appears to show something that did not happen. For a security team, it matters as an instrument of fraud and social engineering, a cloned voice on a telephone call or a fabricated executive on a video call, and as a source of disinformation. Detecting it and responding to it (Lessons 9.2 and 9.3) starts with knowing how it is made, because every detector exploits some trace of a particular generation process. This lesson describes the main families of generators, namely face swapping with autoencoders, generative adversarial networks, diffusion models, face reenactment and voice cloning, and what each requires of an attacker.

## A taxonomy of face manipulation

The word *deepfake* comes from a Reddit user named "deepfakes" who, in late 2017, claimed to have developed a machine learning algorithm for swapping celebrity faces into videos [@tolosana2020]. Tolosana et al. survey facial manipulation in four groups. *Entire face synthesis* creates faces of people who do not exist. *Identity swap* replaces the face of a person in a video by another person's face, which is what "deepfake" originally meant. *Attribute manipulation* changes properties such as age, hair or glasses. *Expression swap*, also called *reenactment*, keeps the target's identity and changes the target's facial expression and mouth movement to match a source actor. The methods differ, and so do the traces they leave.

## Face swapping with a shared encoder

The original deepfake method is built from autoencoders, not from a generative adversarial network. FaceForensics++, the benchmark of [+@rossler2019], describes it as two autoencoders with a shared encoder, trained to reconstruct face images of the source person and of the target person respectively. Write \(E\) for the shared encoder and \(D_A\), \(D_B\) for the decoders of persons A and B. Training minimizes the reconstruction error of each person's faces through that person's decoder, written here as a squared error,

\[
\begin{aligned}
\min_{E, D_A, D_B} \; & \sum_{x \in \mathcal{X}_A} \lVert D_A(E(x)) - x \rVert^2 \\
+ & \sum_{x \in \mathcal{X}_B} \lVert D_B(E(x)) - x \rVert^2,
\end{aligned} \label{eq:faceswap}
\]

where \(\mathcal{X}_A\) and \(\mathcal{X}_B\) are aligned face crops of the two people. The encoder is shared so that it represents pose, expression and lighting in a way common to both faces, while each decoder learns to render one identity. To swap, a face of B is passed through the encoder and then through the decoder of A, \(\hat x = D_A(E(x_B))\), which renders A with B's pose and expression. The output is blended back into B's frame. In FaceForensics++, a face detector crops and aligns the faces, and the generated face is merged into the target frame with Poisson image editing. [[fig:u09-faceswap]] shows the arrangement.

::: figure u09-faceswap
The face-swapping autoencoder of equation \eqref{eq:faceswap}. During training (left), aligned face crops of person A pass through the shared encoder \(E\) and A's decoder \(D_A\), and crops of person B through \(E\) and \(D_B\); each path is trained to reconstruct its input. To produce a swap (right), a frame of B is encoded with \(E\) and decoded with \(D_A\), so A's identity is rendered with B's pose and expression, and the result is blended into B's frame.
:::

The method needs many images of both people and a separate model for each pair. Rössler et al. note that it has to be trained for each pair of videos, which is time-consuming, whereas graphics-based face swapping can run in real time. Later methods remove this cost. In the original method the identity sits in the weights of one person's decoder. SimSwap [@chen2020simswap] feeds the identity in as an extra input, so one trained model can put the face from a single photograph of anyone into a target image. Public datasets were made with several implementations and refinements of this method. Li et al. list, for example, one generated with an open-source tool called faceswap-GAN, and built their own Celeb-DF dataset with an improved synthesis algorithm that raises the resolution of the synthesized faces and reduces color mismatch, inaccurate face masks and temporal flickering [@li2020celebdf].

## Generative adversarial networks

A *generative adversarial network* (GAN) [@goodfellow2014] trains two networks against each other. The generator \(G\) maps a random vector \(z\) drawn from a simple distribution \(p_z\) to a sample \(G(z)\), and the discriminator \(D\) outputs the probability that its input came from the training data, whose distribution is \(p_{\mathrm{data}}\), rather than from \(G\). They play the minimax game

\[
\begin{aligned}
&\min_G \max_D \; V(D, G), \\
&V(D, G) = \mathbb{E}_{x \sim p_{\mathrm{data}}} \big[\log D(x)\big] \\
&\quad + \mathbb{E}_{z \sim p_z} \big[\log \big(1 - D(G(z))\big)\big].
\end{aligned} \label{eq:gan}
\]

For a fixed generator whose samples have density \(p_g\), the best discriminator is

\[
D^*(x) = \frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x) + p_g(x)}, \label{eq:dstar}
\]

and Goodfellow et al. showed that the game's global optimum is reached when \(p_g = p_{\mathrm{data}}\), where \(D^* = 1/2\) everywhere. As a numerical check, at a point where the data density is 0.3 and the generator density is 0.1, the optimal discriminator outputs \(0.3/0.4 = 0.75\); if the generator moves density toward that point until its own density there also reaches 0.3, the output falls to \(0.3/0.6 = 0.5\). In practice the generator is trained to maximize \(\log D(G(z))\) instead of minimizing \(\log(1 - D(G(z)))\), which gives stronger gradients early in training. [[fig:u09-gan]] shows the training loop.

::: figure u09-gan
Training a generative adversarial network, equation \eqref{eq:gan}. The generator turns random noise \(z\) into a sample; the discriminator receives real training images and generated samples and outputs the probability that its input is real. The discriminator is updated to classify better, and the generator is updated through the discriminator's gradient to make its samples classified as real. The two updates alternate.
:::

In the 2020 survey of Tolosana et al., *entire face synthesis* is usually performed with GANs [@tolosana2020]. StyleGAN [@karras2019] generates high-resolution faces from a style-based generator, introduced the Flickr-Faces-HQ (FFHQ) dataset of face photographs, and was released with its source code and pretrained networks. Synthesized faces of this kind have been implicated in fraudulent social media profiles [@carlini2020evading]. A GAN generator, like most image generators, starts from a small spatial representation and enlarges it through upsampling layers, either transposed convolutions or interpolation followed by convolution. That step matters for detection. [+@odena2016] showed that a transposed convolution whose kernel size is not divisible by its stride produces uneven overlap and a checkerboard pattern, and that resizing followed by convolution avoids it in the image. Lab 9 simulates exactly this step.

## Diffusion models

*Denoising diffusion probabilistic models* [@ho2020] generate by learning to reverse a gradual noising process. The forward process adds Gaussian noise to a data point \(x_0\) over \(T\) steps according to a variance schedule \(\beta_1, \dots, \beta_T\),

\[
\begin{aligned}
&q(x_t \mid x_{t-1}) \\
&= \mathcal{N}\big(x_t;\, \sqrt{1 - \beta_t}\, x_{t-1},\, \beta_t I\big),
\end{aligned} \label{eq:forward}
\]

where \(\mathcal{N}(x; \mu, \Sigma)\) is the Gaussian density with mean \(\mu\) and covariance \(\Sigma\), and \(I\) is the identity matrix. With \(\alpha_t = 1 - \beta_t\) and \(\bar\alpha_t = \prod_{s=1}^{t} \alpha_s\), the noisy version at any step can be drawn directly,

\[
\begin{aligned}
&q(x_t \mid x_0) \\
&= \mathcal{N}\big(x_t;\, \sqrt{\bar\alpha_t}\, x_0,\, (1 - \bar\alpha_t) I\big).
\end{aligned} \label{eq:closed-form}
\]

The reverse step \(p_\theta(x_{t-1} \mid x_t)\) is a Gaussian with mean \(\mu_\theta(x_t, t)\) and covariance \(\Sigma_\theta(x_t, t)\), learned by a network with parameters \(\theta\). Ho et al. fix the covariance \(\Sigma_\theta(x_t, t) = \sigma_t^2 I\) to untrained constants, parameterize the mean through a network \(\epsilon_\theta\) that predicts the noise added to \(x_0\), and train it with the simplified objective

\[
\begin{aligned}
&L_{\mathrm{simple}}(\theta) \\
&= \mathbb{E}_{t, x_0, \epsilon} \Big[ \big\lVert \epsilon - \epsilon_\theta(x_t, t) \big\rVert^2 \Big], \\
&x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,
\end{aligned} \label{eq:lsimple}
\]

where \(\epsilon \sim \mathcal{N}(0, I)\) and \(t\) is drawn uniformly. Generation starts from pure noise \(x_T\) and applies the learned reverse step \(T\) times. Ho et al. used \(T = 1000\) and a schedule rising linearly from \(\beta_1 = 10^{-4}\) to \(\beta_T = 0.02\). With that schedule, the signal coefficient \(\sqrt{\bar\alpha_t}\) in \eqref{eq:closed-form} is about 0.95 at \(t = 100\), 0.28 at \(t = 500\) and 0.0064 at \(t = 1000\), so by the last step essentially nothing of the image remains. [[fig:u09-diffusion]] plots both coefficients.

::: figure u09-diffusion
The forward process of a diffusion model with the linear schedule of Ho et al. (\(T = 1000\), \(\beta_t\) rising from \(10^{-4}\) to 0.02), computed from equation \eqref{eq:closed-form}. The signal coefficient \(\sqrt{\bar\alpha_t}\) multiplies the clean image and the noise coefficient \(\sqrt{1 - \bar\alpha_t}\) multiplies the Gaussian noise. The marked points are the values quoted in the text at \(t = 100\), 500 and 1000. Generation runs this process backward with a learned denoiser.
:::

Running a diffusion model in pixel space is expensive. *Latent diffusion* [@rombach2022] trains the diffusion model in the latent space of a pretrained autoencoder, which reduces the cost while keeping image quality, and conditions the denoising network on text or other inputs through cross-attention layers, which Rombach et al. used for text-to-image synthesis among other tasks. A latent diffusion model ends with the autoencoder's decoder, which upsamples the latent representation to a full image; Lesson 9.3 describes a watermark that is built into that decoder.

::: note Check your understanding
In the forward process with the schedule of Ho et al., \(\sqrt{\bar\alpha_t} \approx 0.72\) at \(t = 250\). What fraction of the variance of \(x_{250}\) comes from the noise, for an image whose pixels have unit variance?
:::

::: answer
From equation \eqref{eq:closed-form}, \(x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon\), so for independent \(x_0\) and \(\epsilon\) with unit variance, the variance is \(\bar\alpha_t + (1 - \bar\alpha_t) = 1\) and the noise contributes \(1 - \bar\alpha_t\). With \(\sqrt{\bar\alpha_{250}} \approx 0.72\), \(\bar\alpha_{250} \approx 0.52\), so about 48% of the variance is noise. The factor \(\sqrt{1 - \beta_t}\) in \eqref{eq:forward} keeps the total variance at 1 for any schedule, and the schedule sets how fast the share of signal decays.
:::

## Face reenactment

Reenactment changes what a target person appears to do while keeping who they are. *Face2Face* [@thies2016] reconstructs a three-dimensional face model of the target from a monocular video, tracks the expressions of a source actor captured live with a webcam, transfers the expression to the target model, and re-renders the target's face, retrieving a matching mouth interior from the target video. It runs in real time on commodity hardware. *NeuralTextures*, one of the four FaceForensics++ methods, learns a neural texture of the target together with a rendering network, trained with a photometric reconstruction loss and an adversarial loss [@rossler2019]. In the FaceForensics++ user study, reenactment methods such as Face2Face and NeuralTextures were particularly hard for people to detect, because they change only expressions and leave subtle artifacts. A fabricated participant who has to respond during a live video call requires real-time synthesis such as this. A call that is only watched can be staged with a recording, as in the Hong Kong case of Lesson 9.3.

## Voice cloning and text-to-speech

Voice cloning synthesizes speech in a particular person's voice. [+@jia2018] built a text-to-speech (TTS) system from three separately trained parts. The first is a speaker encoder trained on a speaker verification task (deciding whether a recording comes from a claimed speaker), which maps a few seconds of reference speech to a fixed-length embedding of the speaker's voice. The second is a sequence-to-sequence network based on Tacotron 2, which produces a spectrogram (the energy of the speech in each frequency band over time) from text conditioned on that embedding, and the third is a WaveNet-based vocoder that converts the spectrogram to a waveform. Because the speaker encoder generalizes, the system can speak in the voice of people unseen during training, from a short untranscribed sample and without retraining. The authors noted the potential for misuse, such as impersonating someone's voice without consent. For an attacker, the implication is that a short recording of a person, from a public talk, a voicemail greeting or a social media video, can be enough material to start from. *Voice conversion*, a related method, starts from a recording of another speaker and changes the voice while keeping the words.

::: note Check your understanding
An analyst says that a suspicious video "must be a GAN deepfake, because deepfakes are made with GANs, so our GAN detector should catch it." Identify two problems with the reasoning.
:::

::: answer
First, the original identity-swap deepfakes are made with autoencoders that share an encoder, not with GANs. Reenactment methods such as Face2Face are based on three-dimensional face models and rendering, and newer content may come from diffusion models. Second, even within a family, a detector trained on the traces of one generator often fails on another (Lesson 9.2). The video's generation method is unknown, so no single detector's silence is evidence that it is authentic.
:::

## What each method demands of an attacker

The generation methods differ in what they need as input, and that determines which frauds are practical. Table 9.1 summarizes the methods of this lesson from the attacker's side.

| Method | Changes | Attacker needs | Live use |
|---|---|---|---|
| Identity swap with autoencoders | whose face appears | many face images of both people, a model per pair | after per-pair training; speed not reported in the cited papers |
| Identity swap with one shared model (SimSwap) | whose face appears | one photograph of the person to show | speed not reported in the cited paper |
| Talking face from a photograph (VASA-1) | a still face made to speak | one photograph and a speech recording | up to 40 frames per second in the authors' tests |
| GAN face synthesis | creates a face of nobody | a trained generator (public models exist) | not needed |
| Diffusion (pixel or latent) | creates or edits whole images from text | a trained model and a text prompt | 1,000 steps in Ho et al.; distilled models need 1 to 4 [@sauer2024] |
| Reenactment | expressions and mouth of a real person | video of the target; a webcam for the source actor | real time for Face2Face |
| Voice cloning (TTS) | the voice saying a given text | seconds of the target's speech | depends on the synthesis speed |

Table 9.1. Generation methods of this lesson from the attacker's side. "Live use" states whether the method can produce output during a real-time call; the entries summarize the cited papers and are qualitative.

The table is read from the attacker's point of view, and its entries come from the papers cited in this lesson. Synthesizing a face for a fake profile requires no data about any real person, which is why such faces are cheap and common. Impersonating a specific executive on a call requires material about that person, but very little of it. One photograph can be enough for a face [@chen2020simswap; @xu2024vasa] and seconds of speech for a voice, and both are public for most people in senior roles. A call in which the impersonated person has to respond adds a latency requirement that rules out the slowest methods. These constraints are useful to a defender because they predict which channels an impersonation is likely to use and what an attacker must collect beforehand, and Lesson 9.3 builds response procedures on them.

The methods also differ in what they leave behind. An identity swap generates only the inner face and blends it into the frame, so boundaries, color mismatches and warping around the face are typical traces. A GAN or diffusion model generates every pixel, so traces are spread over the whole image, and upsampling layers leave periodic patterns in the frequency spectrum (Lesson 9.2). Reenactment keeps most of the original frame and changes the mouth and expression, which is why people found it hard to notice. Voice synthesis leaves traces in the spectral and temporal structure of the audio, which audio detectors try to learn. A detector trained on one kind of trace is built for one corner of this table.

## What the lab shows

::: lab lab09-fingerprints
:::

Lab 9 does not generate faces. It isolates one step that most generators share, upsampling a small representation to a full-size image, and simulates three variants on CIFAR-10 photographs (nearest-neighbor, bilinear and a transposed convolution with a fixed kernel). Each variant leaves a different trace in the frequency spectrum, and the lab then measures how detectors trained on one trace fare on the others, which is the subject of Lesson 9.2.

## Summary

The original identity-swap deepfakes are produced by autoencoders with a shared encoder and one decoder per person; one person's decoder is applied to the encoding of the other person's face, and the result is blended into the target frame. GANs train a generator against a discriminator and, in the 2020 survey of Tolosana et al., were the usual tool for synthesizing faces of people who do not exist. Diffusion models learn to reverse a fixed noising process and, run in the latent space of an autoencoder and conditioned on text, power text-to-image systems. Reenactment changes expressions using a tracked three-dimensional face model, in real time in the case of Face2Face, and voice cloning conditions a text-to-speech system on a speaker embedding computed from seconds of audio. Each pipeline leaves different traces, which is both what makes detection possible and why a detector built for one pipeline may not see another.
