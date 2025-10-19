# The Zero-Step Thinking 

<div  align="center">  
<img src="assets/github.png" width="40%"> 
</div>
<!-- </p> -->
Official implementation of "The Zero-Step Thinking: An Empirical Study of Mode Selection as a Harder Early Exit Problem in Reasoning Models" paper.

## 💥News💥
* 🔥🔥🔥[**Oct, 2025**]  Our paper "The Zero-Step Thinking: An Empirical Study of Mode Selection as a Harder Early Exit Problem in Reasoning Models" is accepted by NeurIPS 2025 <a href="https://efficient-reasoning.github.io/">Efficent Reasoning Workshop</a>.

## Requirements
```
conda create -n zero-think
conda activate zero-think
pip install -r requirements.txt
```
## Data Preparation

We provide the available probing models in  `./probe_collection/probe.tar.gz`.  
In order to extract it, run the command `tar -xzvf probe.tar.gz` in your terminal.

If you want to rerun the process to train your own probe, please refer <a href="https://github.com/AngelaZZZ-611/reasoning_models_probing">here</a>.


## Running Scripts
We provide detail command for different methods in Early Exit:
### Entropy and DEER
```
bash adaptive_think_by_thr_deer.sh
```
where you can change `PROBE` with "entropy or "deer" to see different results.
### Probe
```
bash adaptive_think_by_thr_probe.sh
```
where you can change `PROBE` with "math or "aime" to use different probing models.

### Prompt-based methods
```
bash adaptive_think_by_thr_prompt.sh
```
where you can change `PROBE` with "ft (FlashThink), "conf" (PromptConf), "dynasor" (Dynasor-CoT) or "pre" (Pre-Judge) to use different prompt-based methods.


## Citation
If you find our work useful in your research and would like to cite our project, please use the following citation:
```

```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Trae1ounG/Zero_Step_Thinking&type=Date)](https://star-history.com/#Trae1ounG/Zero_Step_Thinking&Date)