- **Store package logos, VCLibs, Settings cleanup, first-run notice, and LFM licences.**
  `uwp/Assets` ships generated logos and splash from `docs/assets/social.svg`
  (mark on `#0E1116`, lowercase wordmark on Wide and Splash only). Both
  manifests declare Square71 and Square310 DefaultTile sizes. The Store
  manifest always depends on `Microsoft.VCLibs.140.00` so the Store can
  install the APP CRT. Store Settings omits the Personalize block, the LAN
  API samples toggle, and **Train on my feedback**; Developer Mode is
  unchanged. The Before you start notice states on-device processing, Hugging
  Face downloads, GitHub reports, and that this is an independent project.
  The Store package includes the LFM Open License texts for `lfm25-230m` and
  `lfm25-350m`. Refs #971.
