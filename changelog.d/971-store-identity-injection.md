- **Store SKU package identity is injected at build time.**
  `uwp/AppxManifest.store.xml` keeps placeholders; the `store_sku` CI lane
  and a local `-StoreSku` build fill them from the `store` environment
  secrets. Missing secrets fail closed. Store packages keep version
  revision 0. The Store title is `xllama`; the Store family is Xbox only.
  Developer Mode identity and stamping are unchanged.
  Refs #971.
