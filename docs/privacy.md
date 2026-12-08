# xllama privacy policy

**Last updated:** 2 December 2026
**Applies to:** the xllama app distributed through the Microsoft Store ("Store
edition"), and the xllama builds published on GitHub.
**Controller:** Gianluca Mazza, publisher of xllama (Italy).
**Privacy contact:** info@gianlucamazza.it, for privacy and data protection
(GDPR) requests only.
**Other questions and content reports:** GitHub Issues,
https://github.com/gianlucamazza/xllama/issues. Do not include personal
information there.

Independent project, not affiliated with or endorsed by Microsoft.

## Summary

xllama runs AI models on your device (language models; builds published on
GitHub can also include image generation). Your prompts, chats and generated
content are processed on the device and are not sent to the developer. The app
has no account system, no advertising, no analytics and no crash-reporting
service.

## Store edition

The Store edition is a reduced build. It has no image generation, no
dictation and no microphone access, no local-network (LAN) API, no USB model
loading and no debug or headless modes.
The only network permission it uses is outbound internet access, to download
model files. Builds published on GitHub for Developer Mode can include an
optional local-network API, which is off by default; it is described in the
project documentation.

## Data that stays on your device

The following are stored only in the app's own storage on your device:

- downloaded model files;
- chat history and settings;
- feedback you give on a reply: when you rate or comment on a reply, the app
  saves that prompt and reply together with your feedback, on the device only;
- personalisation data (Developer Mode builds only): if you start Personalize in Settings, the app builds on the device a trained copy of a language model and the training files, derived from the prompts and replies you rated, to adapt its replies;
- the content filter setting: only your opt-in choice (on or off) and, where
  an age confirmation is required, the date of that confirmation. The filter
  does not store prompts, replies, logs or counts of filtered content, and
  sends nothing over the network;
- app log files used for troubleshooting.

The developer does not receive these files. You can delete a downloaded model
in Settings. You can delete all of this data by clearing the app's data or
uninstalling the app.

Dictation (Developer Mode builds only): the app records from the microphone
only while you dictate (while you hold X, or between two presses of Dictate).
The audio is kept in memory, transcribed on the device and then discarded. It
is never written to storage, chat history or logs, and never leaves the device.
The text goes into the prompt box, where it is handled like anything you type.
The app stores only your dictation settings: the language, the speech-to-text
model and the microphone you chose.

## Data that leaves your device

**Model downloads.** No model comes with the app. When you choose a model to
download, your device connects to GitHub (GitHub Releases) or
Hugging Face to fetch the files. Like any download, this request reveals your
IP address and basic technical details (such as the user agent) and the name of
the file you request, which shows the model you chose, to that service and any
content delivery network these services use. The service processes them as an
independent controller under its own privacy policy:

- GitHub:
  https://docs.github.com/site-policy/privacy-policies/github-general-privacy-statement
- Hugging Face: https://huggingface.co/privacy

The developer does not receive or log these requests.

**Content reports.** If you use "Report inappropriate generated content" in
Settings, your browser opens a GitHub issue form. Anything you submit there is
public on GitHub and is processed by GitHub under its own privacy statement.
The developer uses reports only to review and act on them, including removing
models from the catalogue. The legal basis is the developer's legitimate
interest in keeping the app safe and in meeting the content rules of the stores where it is
distributed (GDPR Art. 6(1)(f)). Do not include personal information in
reports. Reports are kept as long as the issue is relevant and you can ask for
their removal.

**Microsoft Store.** If you got xllama from the Microsoft Store, Microsoft
processes your acquisition, installation and update data as a separate,
independent controller (not a joint controller with the developer) under the
Microsoft Privacy Statement (https://privacy.microsoft.com/privacystatement).
The developer may receive aggregated, non-identifying statistics from
Microsoft, such as download counts. The developer does not request crash dumps
that contain personal information.

## Children

xllama is not directed at children. It generates open-ended content, and its
age rating reflects this.

## Your rights

If you are in the EU/EEA or the UK, you have the right to access, rectify,
erase, restrict or object to processing of your personal data, and to data
portability, to the extent these apply. To exercise them, write to
info@gianlucamazza.it. You can also lodge a complaint with a supervisory
authority; in Italy, this is the Garante per la protezione dei dati personali
(https://www.garanteprivacy.it).

Because the developer does not collect data through the app, most requests will
concern GitHub issue reports or will need to be directed to GitHub, Hugging
Face or Microsoft.

## Security

Model files are downloaded over HTTPS from a signed catalogue and checked
against a pinned hash before use.

## Changes

Changes to this policy are published at this address with a new "Last updated"
date, and noted in the app's CHANGELOG.

**Public privacy URL:**
<https://gianlucamazza.github.io/xllama/privacy.html>
(GitHub Pages, `docs/` on `main`). Markdown source of record is this file.
