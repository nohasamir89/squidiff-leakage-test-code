# Supplementary Video 1: how each model generates the cells of one held-out condition

The video shows, for the condition of Fig. 1e (SW480, artesunate, 50 nM, plate 4; compound split 1, seed 0), the
cells at evenly spaced steps of their generation: left the original model (diffusion sampler, 1,000 steps), right the
rewired model (flow matching, 50 Euler steps). Both start from the same random noise. The last frame is Fig. 1e. The
video adds no result to the paper.

## Files

| File | What it is |
|---|---|
| `Supplementary_Video_1.mp4` | The video (1280 x 720, 15 s). |
| `check_video_inputs.py` | Read-only check run before the job: where the code and model files of the scored runs are, and whether they still have the recorded checksums. |
| `make_video_steps.py` | Generates the cells of the one condition again with the code, model files, input cells and random seed of the scored run, records the cells at every step, and writes nothing unless the last step equals the stored cells of the scored run. The evaluation code is executed unchanged; the recording is added in memory. The rule, fixed before the run, is in its header. |
| `run_video_steps.sh` | The Slurm job that ran it (one GPU; job 19621074). It unpacks the code of the evaluation commit from git first, because two code files have changed since the scored runs. |
| `video_steps_base.npz`, `video_steps_recipe.npz` | Output: 51 frames per model (50 evenly spaced steps and the final cells) on the two axes of Fig. 1e, with the spread, the distance to the measured cells and the shares of zero and negative entries per frame. `base` is the original model, `recipe` the rewired model. |
| `video_steps_base.json`, `video_steps_recipe.json` | Output: the checks of the job (last step identical to the stored cells; coordinates equal to the Fig. 1e file) and the checksums of the inputs. |
| `make_video.py` | Draws the video from the four output files (needs matplotlib and ffmpeg). |

## Rebuild the video

    python make_video.py

It writes `out/Supplementary_Video_1.mp4`. The typeface is Liberation Sans if the folder of the assembled figures is
present, otherwise the default sans-serif; the picture is otherwise the same.
