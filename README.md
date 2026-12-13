![Face comparison · A Flask and Socket.IO prototype](.github/readme/detector.svg)

This prototype compares a submitted face with previously stored examples. I built two ways to try the same comparison, a single HTTP request and a stream of browser frames.

## How a comparison works

| Stage | What happens in [Api.py](Api.py) |
| :--- | :--- |
| Reference image | The upload route extracts a face and stores an image and its numerical representation in SQLite. |
| New image | A request or Socket.IO frame supplies a second image for comparison. |
| Result | The application compares the vectors and returns a match, no match or an error if it cannot find a face. |

[Browse the HTML views](templates/) &nbsp; · &nbsp; [Read the comparison code](Api.py)

## Interpreting the score

The displayed percentage comes from `(1 − distance) × 100`. Treat it as a similarity indicator. The prototype has no calibrated probability of identity or independently measured accuracy.

Use synthetic images or photos supplied with consent for local testing. The SQLite file contains face images and numerical representations. Keep that file out of source control.

<details>
<summary><strong>Em português</strong></summary>

Este protótipo em Flask e Socket.IO compara imagens enviadas por HTTP ou por quadros do navegador com exemplos armazenados no SQLite. O percentual exibido deriva da distância entre vetores. Ele não comprova a identidade de uma pessoa. Para testes locais, use imagens sintéticas ou autorizadas.

</details>

---

[João Victor Brandini](https://github.com/Stawyn) · [LinkedIn](https://www.linkedin.com/in/joaovictorbrandini/)
