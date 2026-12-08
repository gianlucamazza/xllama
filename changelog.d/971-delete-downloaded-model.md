- **A downloaded model can be deleted from Settings.** Both editions list
  catalogue-style model directories under `LocalState\models\` that have a
  `.complete` marker, with the space each one uses and the free space on that
  volume. Pick one, press **Delete downloaded model...**, and confirm. A model
  that is loaded cannot be deleted. Chat, training and image generation must
  be idle. If you delete the model you had selected, the app asks you to
  choose a model again. If you delete a model that was not selected, Settings
  reopens. The LAN API still refuses catalogue ids on `DELETE /api/delete`;
  trained models keep their own Settings control (#971).
