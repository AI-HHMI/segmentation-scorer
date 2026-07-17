# segmentation scorer
Testing the development of a quality metric for masks

Overall outline:
- scripts/train.py entry script
- get a triplet of samples
  - should load a sample S from the miao dataloader
  - label S the "better" sample
  - corrupt the mask of S to generate the "worse" sample
  - pick one of "better" or "worse" sample to have "anchor" sample
  - use same augmentation for better and worse samples, and different augmentation for anchor sample
- run architecture to get a score for each of the samples
  - run mia muvit on each of the volumes to get embedding
  - encode the mask sequences as embedding
  - cross attention of each mask with volume embedding 
  - attention pooling of resulting latent vectors to get score per mask sequence
- supervise with triplet loss
  - minimize difference in scores between better 

Reference repositories:
- https://github.com/AI-HHMI/mia-muvit (core architecture)
- https://github.com/AI-HHMI/miao (data loader) 
- https://github.com/AllenNeuralDynamics/posetail (similar scorer architecture for pose)
- https://github.com/warpem/miss-alignment (original triplet loss for quality ranking)
- https://github.com/facebookresearch/sam2 (effective mask encoding)

