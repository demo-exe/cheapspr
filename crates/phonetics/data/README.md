# CMU Pronouncing Dictionary

`cmudict.dict.gz` is a copy of `cmudict.dict` from <https://github.com/cmusphinx/cmudict>,
commit `0f8072f814306c5ee4fbf992ed853601b12c01f9` (2024-12-17). `src/english.rs` embeds it into
the binary.

The copy differs from upstream in one way: trailing `# ...` comments and the whitespace before them
were removed before compression. To reproduce the unpacked file in an upstream clone:

```sh
git show 0f8072f:cmudict.dict | sed -E 's/[[:space:]]*#.*$//'
```

The sha256 of the unpacked file is
`56e13f04ce9ae9561326b95839b9c0f103ba22d9003ca5f96ca14055244fa7f6`.

[CMUDICT-LICENSE](CMUDICT-LICENSE) is an unmodified copy of upstream's `LICENSE`. Binaries that embed
the dictionary must be distributed with this text.
