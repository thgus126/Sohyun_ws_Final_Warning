# Review UI access from a personal PC

Run the HTTP server on the dataset server from the project root:

```bash
/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 -m http.server 8765 \
  --bind 127.0.0.1 --directory outputs/geometry_review_v1
```

On the personal PC, keep an SSH tunnel open (replace `SERVER_HOST` with the
same host used for the normal SSH login):

```bash
ssh -N -L 8765:127.0.0.1:8765 ave@SERVER_HOST
```

Then open `http://127.0.0.1:8765/index.html` in the personal PC browser. This
avoids exposing the review server to the network. To review a different bundle,
stop the server and change the `--directory` argument, for example to
`outputs/annotation_review_train_v1`.

Opening the server's `/media/...` path directly in the personal browser cannot
work: that path exists only on the remote server. A 404 also occurs if the HTTP
server was started from the wrong directory or the URL omitted `index.html`.
