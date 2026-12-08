- **Settings lists an incomplete downloaded-model leftover so you can retry
  deleting it.** A catalogue-style directory under `LocalState\models\`
  without a `.complete` marker (an interrupted delete, or a download that did
  not finish) shows as incomplete in the delete box, with the same
  confirmation. It is not marked downloaded in Choose a model. Removal uses
  the same `.removing` marker as `DELETE /api/delete`, finished on the next
  removal or at start (#1165).
