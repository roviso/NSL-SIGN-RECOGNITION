# Viva preparation (Task 7: 10-minute demo + 10 minutes of questions)

If you can't explain your own work, Tasks 3–5 can be capped. Practise answering these out loud. Add your own answers below each question as you build.

## Demo plan (10 minutes)

1. (1 min) The problem and who it helps.
2. (2 min) Pipeline diagram: classical vs deep.
3. (4 min) Live webcam: sign 5–6 letters with your own hand (you are an unseen signer). Show one letter it gets wrong and explain why.
4. (2 min) Key result table: classical vs deep on unseen signers.
5. (1 min) One limitation and one next step.

Backup: a recorded screen video of the demo, and the app also running on a test image folder.

## Likely questions

**Theory**
- What does a 3×3 Sobel kernel do? Walk me through your worked example.
- Why HSV (or YCrCb) for skin detection instead of RGB?
- How does HOG build its feature vector? What do cell size and number of bins change?
- What does the SVM's C parameter do? Why an RBF kernel?
- What is transfer learning, and why freeze layers first?
- What does Grad-CAM show, and how is it computed?

**Design**
- Why split by signer? How could adjacent frames leak across splits?
- Why no horizontal flip in augmentation?
- Why macro-F1 instead of accuracy?
- Why did you choose MobileNet over a bigger model?
- How do you normalise MediaPipe landmarks, and why?

**Results**
- Which letters are confused most, and why?
- Does the model work equally well for beginners and experts? For dark videos?
- Why does the local MobileNetV2 comparison carry more weight than published training accuracy?

**Ethics**
- What privacy issues come with filming people's faces and hands?
- What does CC BY 4.0 allow you to do, and what must you do?
- How could this system be misused or cause harm? What would you change before real deployment?
- Should Deaf community members be involved in designing it? How?
