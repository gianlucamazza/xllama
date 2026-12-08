- **A downloaded model can be deleted from Settings.** Both editions list
  the models in `LocalState\models\` with the space each one uses and the
  free space on that volume. Pick one, press **Delete downloaded model...**,
  and confirm. A model that is loaded cannot be deleted. If you delete the
  model you had selected, the app asks you to choose a model again. The LAN
  API still refuses catalogue ids on `DELETE /api/delete`; trained models
  keep their own Settings control (#971).
