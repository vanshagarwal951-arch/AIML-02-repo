> **Reflection: Chest X-ray AI Review Platform**

For this project I built a system where chest X-rays go into an Orthanc DICOM server, a model analyses them, and a doctor can look at the result with a heatmap and approve or reject it. I did it alone, so I handled every part myself.

One thing I want to say first: I did not train the model. I used the pretrained DenseNet121 from torchxrayvision (`densenet121-res224-all`). Everything around it is what I built.

**What I worked on**

*Data:* I took a sample of 100 images from NIH ChestX-ray14 (seed 42). The official copy on Google Cloud needed a login, so I used a public Hugging Face mirror and downloaded only the PNGs I needed using HTTP Range requests. I tracked the sample with DVC.

*Model side:* I wrapped the model with MONAI crop and resize preprocessing, added top-k predictions, and stored a model version string with every result. I also wrote `scripts/eval.py`, which gave a macro ROC AUC of 0.766 on the 100 images. I see this as a check that my pipeline works, not as a claim about how good the model is.

*Explainability:* I added Grad-CAM. The model's last activation layer was not directly hookable, so I had to write a small wrapper around it. After that I ran a randomization sanity check (from Adebayo et al. 2018). The mean Spearman correlation between the pretrained and random-weight heatmaps was 0.040, using 12 of 16 images, since 4 maps were constant and I excluded them.

*DICOM and Orthanc:* I converted 20 PNGs into DICOM files with synthetic patient IDs and uploaded them to Orthanc. Then I wrote a poller that reads Orthanc's `/changes` feed and waits about 5 seconds for a study to become stable before running inference.

*Backend:* FastAPI with SQLite, demo users from environment variables, signed tokens, and CORS. The audit log is insert-only. Database triggers block UPDATE and DELETE, there are no PUT, PATCH or DELETE routes, and I wrote a test that checks this.

*Frontend:* A React (Vite) viewer with a study list, the scan image, a Grad-CAM toggle with an opacity slider, confidence bars, Approve/Reject with a comment box, and a review history.

*DevOps:* Docker Compose runs Orthanc, the API and the viewer together. I wrote 14 pytest tests. I also had to fix a few setup problems: my C: drive filled up during the image build, so I moved Docker's disk to F:, the Docker CLI was not on PATH, and the Orthanc tag `26.11.1` actually reports Orthanc 1.13.1.

**Limitations**

- The AUC values are probably higher than they should be, because the model's pretraining data includes NIH ChestX-ray14. They are also very noisy, since 7 of 13 findings have 5 or fewer positive cases.
- Passing the randomization check only shows that the heatmaps depend on the model weights. It does not prove they point at the correct part of the anatomy.
- The scores are not calibrated, there is no check for out-of-distribution images, and only the first image of each study is analysed.
- The login is only for demo purposes, and the "radiologist" is a demo user, not a real clinician.

**What I would do differently**

- Test on a dataset that is not part of the pretraining data from the start, and add bootstrap confidence intervals.
- Check disk space and Docker setup before the first big build, instead of fixing it halfway through.
- Make the audit log hash-chained, so even editing the database file directly would be detectable.
- Show the viewer to a real radiologist and ask whether the workflow and heatmaps are actually useful.
