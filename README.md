# GOMPSNR
This is the repository for the work "GOMPSNR: Reflourish the Signal-to-Noise Ratio Metric for Audio Generation Tasks", accepted by AAAI 2026.


## 🔍 Abstract
In the field of audio generation, signal-to-noise ratio (SNR) has long served as an objective metric for evaluating audioquality. Nevertheless, recent studies have shown that SNR and its variants are not always highly correlated with human perception, prompting us to raise the questions: Why does SNR fail in measuring audio quality? And how to improve its reliability as an objective metric? In this paper, we identify the inadequate measurement of phase distance as a pivotal factor and propose to reformulate SNR with specially designed phase-distance terms, yielding an improved metric named GOMPSNR. We further extend the newly proposed formulation to derive two novel categories of loss function, corresponding to magnitude-guided phase refinement and joint magnitude-phase optimization, respectively. Besides, extensive experiments are conducted for an optimal combination of different loss functions. Experimental results on advanced neural vocoders demonstrate that our proposed GOMPSNR exhibits more reliable error measurement than SNR. Meanwhile, our proposed loss functions yield substantial improvements in model performance, and our wellchosen combination of different loss functions further optimizes the overall model capability. 

<p align="center">
    <img src="figures/highlights.png" width="400"/>
</p>


## 📊 Experimental Results
<p>
Objective results of different vocoder models with various combinations of loss function on the LibriTTS Dataset.



<p align="center">
    <img src="figures/libritts.png" width="800"/>
</p>

<p>
    Vocoders used in our experiments: 
    <a href="https://github.com/gemelo-ai/vocos">Vocos</a> |
  <a href="https://github.com/YangAi520/APNet">APNet</a> |
  <a href="https://github.com/redmist328/APNet2">APNet2</a> |
  <a href="https://github.com/Andong-Li-speech/RNDVoC">RNDVoc</a>
</p>

## 📌 Notes
<p>We suggest to replace the magnitude and phase output head in Vocos with real and imaginary output head when using our proposed losses. </p>
<p>For the hyper-parameters of the loss function, please refer to <a href="https://github.com/Andong-Li-speech/RNDVoC/blob/master/cfgs/libritts/mid_rnd_shared_ende_libritts_config.json">RNDVoc. </a></p>
