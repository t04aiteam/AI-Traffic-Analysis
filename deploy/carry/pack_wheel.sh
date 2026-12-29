#!/usr/bin/env bash
# Turn the onnxruntime-gpu wheel into the tar the kit ships (build.sh runs this on the Mac).
#
#   bash deploy/carry/pack_wheel.sh <wheel> <out.tar.gz>
#
# A wheel is a zip. This one holds two folders to copy into site-packages and nothing to run, so the
# server needs no pip. Refused: any path outside the two folders, any link, any file that is not
# exactly what the wheel's RECORD says. The same wheel always gives the same tar.
set -euo pipefail

die() { echo "pack_wheel: $*" >&2; exit 1; }
wheel="${1:?usage: pack_wheel.sh <wheel> <out.tar.gz>}"
out="${2:?usage: pack_wheel.sh <wheel> <out.tar.gz>}"
name="${wheel##*/}"
info="$(cut -d- -f1-2 <<<"$name").dist-info"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/carry-wheel.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT

# Before unpacking: names and types, as the zip lists them.
unzip -Z1 "$wheel" > "$tmp/names" || die "$name is not a zip"
while IFS= read -r path; do
  case "$path" in *[!A-Za-z0-9._/+-]*|/*|*//*|../*|*/../*|*/..) die "unusual path in $name: $path" ;; esac
  case "$path" in onnxruntime/*|"$info"/*) ;; *) die "$name holds more than onnxruntime/ and $info/: $path" ;; esac
done < "$tmp/names"
links="$(unzip -Z "$wheel" | awk '/^[lbcps][r-]/ { print $NF }')"
[ -z "$links" ] || die "$name holds a link or a special file: $links"

mkdir "$tmp/pkg"
unzip -q "$wheel" -d "$tmp/pkg"
odd="$(find "$tmp/pkg" ! -type d ! -type f)"
[ -z "$odd" ] || die "$name holds a link or a special file: $odd"
perl -MDigest::SHA -MFile::Find -e '
  my ($folder, $record) = @ARGV;
  chdir $folder or die "$folder: $!\n";
  open my $lines, "<", $record or die "no $record\n";
  my %want;
  while (<$lines>) {
    s/\r?\n$//;
    my ($path, $hash) = /^([^,"]+),([^,]*),\d*$/ or die "odd line in RECORD: $_\n";
    die "RECORD lists $path twice\n" if exists $want{$path};
    $want{$path} = $hash;
  }
  delete $want{$record};
  find({ no_chdir => 1, wanted => sub {
    return if -d $_;
    (my $path = $_) =~ s{^\./}{};
    return if $path eq $record;
    my $hash = delete $want{$path};
    die "$path is not in RECORD\n" if !defined $hash;
    (my $got = "sha256=" . Digest::SHA->new(256)->addfile($_, "b")->b64digest) =~ tr{+/}{-_};
    die "$path is not the file RECORD lists\n" if $got ne $hash;
  } }, ".");
  die "RECORD lists files the wheel lacks: @{[sort keys %want]}\n" if %want;
' "$tmp/pkg" "$info/RECORD" 2> "$tmp/err" || die "$name: $(cat "$tmp/err")"

# A carry brings no model files. The wheel's three are samples for its documentation, 1 KB together.
find "$tmp/pkg/onnxruntime" -name '*.onnx' -exec rm {} +
perl -ni -e 'print unless /^[^,]*\.onnx,/' "$tmp/pkg/$info/RECORD"

# Root's, readable by all, writable by none; one date and one order; no macOS ._* files or xattrs.
chmod -R u=rwX,go=rX "$tmp/pkg"
find "$tmp/pkg" -exec env TZ=UTC touch -t 202501010000 {} +
(cd "$tmp/pkg" && find onnxruntime "$info" | LC_ALL=C sort) > "$tmp/list"
COPYFILE_DISABLE=1 tar --no-xattrs --format ustar --uid 0 --gid 0 --uname '' --gname '' \
  -cf "$tmp/pkg.tar" -C "$tmp/pkg" -n -T "$tmp/list"
tar -tf "$tmp/pkg.tar" | sed 's|/$||' | cmp -s - "$tmp/list" || die "the tar does not hold exactly the files that were checked"
gzip -9 -n -c "$tmp/pkg.tar" > "$out.part"
mv "$out.part" "$out"
echo "$(grep -vc '/$' "$tmp/names") files of $name match its RECORD; packed as ${out##*/}, $(( $(wc -c < "$tmp/pkg.tar") / 1024 )) KB unpacked"
