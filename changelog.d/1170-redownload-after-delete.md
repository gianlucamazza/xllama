- **A re-download after an interrupted delete is kept.** Settings delete
  writes a `.removing` marker; if that delete fails, a later download, USB
  import or rollback of the same id used to leave the marker in place, and
  the next launch deleted the new copy. Starting a write now drops
  `.removing` with `.complete`. Start-up recovery still finishes any
  directory that has `.removing`, including the window that has both
  markers (#1170).
