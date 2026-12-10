- **Make, show and remove the LAN API token from Settings.** Settings → LAN
  API says whether the token is on, off or invalid, and has **Make a token**
  (**New token** once one is set), **Show token** and **Remove token**. A made
  token is 160 random bits from the system's random source, in 32 characters
  grouped by four (`7K3Q-M0XA-…`) without letters that read alike across a
  room. A change applies to the next request without restarting the endpoint
  (#1195).
