- **Store SKU package identity is injected at build time.**
  `uwp/AppxManifest.store.xml` keeps placeholders; the `store_sku` CI lane
  and a local `-StoreSku` build write an injected copy from the `store`
  environment secrets (the committed file is never rewritten). Missing
  secrets fail closed. A `store-compile` job on pull requests compiles
  against the placeholders with no secrets and no package. Store packages
  keep version revision 0. The Store title is `xllama`; the Store family is
  Xbox only. Developer Mode identity and stamping are unchanged.
  Refs #971.
