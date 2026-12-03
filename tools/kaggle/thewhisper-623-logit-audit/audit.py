"""One network-enabled CUDA audit of retained evidence; no models or native build."""
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import zipfile

SOURCE = "203ef7fead92786672ca11c4941c1b09dbd8bfe9"
MANIFEST_SHA = "3ed82c80f8d3dbe8ab81bb51814d98c05763cdb558dcf376673bd6963e493628"
OUT = Path('/kaggle/working/logit-audit.json')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def floats(data):
    require(len(data) == 51866*4, 'Expected exactly51866 little-endian float32 logits')
    result = struct.unpack('<51866f', data)
    require(all(math.isfinite(x) for x in result), 'Nonfinite logits')
    require(math.fsum(x*x for x in result)>0, 'Zero logit norm')
    return result


def cpu_metrics(a, b):
    aa = math.fsum(x*x for x in a)
    bb = math.fsum(y*y for y in b)
    ab = math.fsum(x*y for x,y in zip(a,b))
    return {'cosine': ab/math.sqrt(aa*bb),
            'relative_l2': math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/aa)}


"""Private GPU-audit input fetcher: fixed owned artifacts, metadata checked first.

Call fetch_evidence(token, destination) with a token supplied in memory by the
caller harness. No network or credential operation occurs on import. This file
performs no tensor math, model loading, provider allocation or CLI execution.
"""
import io
import zipfile
import hashlib

import json

from pathlib import Path, PurePosixPath

import re

import stat

import struct

import urllib.error

import urllib.parse

import urllib.request

import zlib

REPO = "CrispStrobe/CrispASR"

MAX_ARCHIVE = (1 << 32) - 1

MAX_READ = 8 << 20

MAX_TOTAL_READ = 64 << 20

MAX_CENTRAL = 4 << 20

MAX_MEMBER = 8 << 20

MAX_EXTRACTED = 64 << 20

MAX_ENTRIES = 4096

ALLOWED = re.compile(r"prepared/(?:(?:manifest|COMPLETE)\.json|cases/[^/]+/(?:logits\.f32|reference\.json))\Z")

EOCD = struct.Struct("<4s4H2LH")

CENTRAL = struct.Struct("<4s6H3L5H2L")

LOCAL = struct.Struct("<4s5H3L2H")

class Rejected(ValueError):
    pass

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

class HttpRanges:
    def __init__(self, url, archive_bytes, open_fn=None):
        if (isinstance(archive_bytes, bool) or not isinstance(archive_bytes, int) or
                not EOCD.size <= archive_bytes <= MAX_ARCHIVE):
            raise Rejected("verified archive byte size must be an integer in ZIP32 bounds")
        self._url = url
        self._open = open_fn or urllib.request.build_opener(NoRedirect()).open
        self.total = archive_bytes
        self.body_bytes = 0

    def _read(self, start, length):
        if (not isinstance(start, int) or not 0 < length <= MAX_READ or
                start < 0 or start + length > self.total):
            raise Rejected("invalid or excessive range")
        header = f"bytes={start}-{start + length - 1}"
        request = urllib.request.Request(self._url, headers={"Range": header, "Accept-Encoding": "identity"})
        try:
            response = self._open(request, timeout=30)
        except urllib.error.HTTPError as error:
            code = error.code
            error.close()
            raise Rejected(f"artifact range returned HTTP {code}") from None
        except Exception:
            raise Rejected("artifact range transport failed") from None
        with response:
            # Validate status and all declared bounds BEFORE reading any body.
            if response.status != 206:
                raise Rejected("artifact host must honor HTTP Range with 206")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise Rejected("missing or malformed Content-Range")
            first, last, total = map(int, match.groups())
            expected_start = start
            expected_end = start + length - 1
            count = last - first + 1
            if (not 0 < total <= MAX_ARCHIVE or first != expected_start or last != expected_end or
                    not 0 <= first <= last < total or not 0 < count <= length or
                    count + 1 > MAX_READ or self.body_bytes + count + 1 > MAX_TOTAL_READ):
                raise Rejected("artifact range or total-byte bound violated")
            if total != self.total:
                raise Rejected("Content-Range total disagrees with verified archive size")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise Rejected("encoded HTTP range is unsupported")
            size = response.headers.get("Content-Length")
            if size is not None and (not size.isdigit() or int(size) != count):
                raise Rejected("Content-Length disagrees with range")
            try:
                data = response.read(count + 1)
            except Exception:
                raise Rejected("artifact range body read failed") from None
            self.body_bytes += len(data)
            if len(data) != count:
                raise Rejected("truncated or excessive range body")
            return data

    def tail(self):
        # Azure may ignore suffix ranges. Use the independently verified API
        # size for an explicit final 22-byte range, with HTTP206 still mandatory.
        return self.at(self.total - EOCD.size, EOCD.size)

    def at(self, start, length):
        if start + length > self.total:
            raise Rejected("range outside known archive")
        return self._read(start, length)

def valid_path(name):
    if (not name or name.startswith("/") or "\\" in name or ":" in name or
            any(ord(c) < 32 for c in name) or
            any(part in ("", ".", "..") for part in name.rstrip("/").split("/"))):
        raise Rejected("unsafe ZIP member path")
    return name

def extras(data):
    while data:
        if len(data) < 4:
            raise Rejected("truncated ZIP extra field")
        kind, length = struct.unpack_from("<HH", data)
        if kind == 1:
            raise Rejected("ZIP64 is unsupported")
        if 4 + length > len(data):
            raise Rejected("invalid ZIP extra-field length")
        data = data[4 + length:]

class RangeZip:
    def __init__(self, source):
        self.source = source
        tail = source.tail()
        position = tail.rfind(b"PK\x05\x06")
        if position < 0 or position + EOCD.size > len(tail):
            raise Rejected("ZIP32 end record missing")
        sig, disk, cd_disk, count_disk, count, size, offset, comment = EOCD.unpack_from(tail, position)
        eocd_at = source.total - len(tail) + position
        if (count == 65535 or count_disk == 65535 or size == 0xffffffff or offset == 0xffffffff or
                tail[max(0, position - 20):position - 16] == b"PK\x06\x07"):
            raise Rejected("ZIP64 is unsupported")
        if (disk or cd_disk or count_disk != count or count > MAX_ENTRIES or
                position + EOCD.size + comment != len(tail) or size > MAX_CENTRAL or
                offset + size != eocd_at):
            raise Rejected("unsupported or inconsistent ZIP directory")
        directory = source.at(offset, size) if size else b""
        self.cd_offset = offset
        self.entries = {}
        pos = 0
        for _ in range(count):
            if pos + CENTRAL.size > len(directory):
                raise Rejected("truncated ZIP directory record")
            values = CENTRAL.unpack_from(directory, pos)
            sig, made, needed, flags, method, _, _, crc, packed, unpacked, names, extra, comments, disk, _, attr, local = values
            end = pos + CENTRAL.size + names + extra + comments
            if (sig != b"PK\x01\x02" or needed > 20 or flags & ~0x080e or method not in (0, 8) or
                    disk or end > len(directory) or names > 4096 or local >= offset or
                    packed == 0xffffffff or unpacked == 0xffffffff or local == 0xffffffff):
                raise Rejected("encrypted, ZIP64 or unsupported ZIP entry")
            raw_name = directory[pos + CENTRAL.size:pos + CENTRAL.size + names]
            try:
                name = valid_path(raw_name.decode("utf-8" if flags & 0x800 else "cp437"))
            except UnicodeError:
                raise Rejected("invalid ZIP filename encoding") from None
            extras(directory[pos + CENTRAL.size + names:pos + CENTRAL.size + names + extra])
            if name in self.entries or (made >> 8 == 3 and stat.S_ISLNK(attr >> 16)):
                raise Rejected("duplicate ZIP path or symbolic link")
            self.entries[name] = (raw_name, needed, flags, method, crc, packed, unpacked, local)
            pos = end
        if pos != len(directory):
            raise Rejected("unexpected directory trailer")

    def member(self, name):
        if not ALLOWED.fullmatch(valid_path(name)) or name not in self.entries:
            raise Rejected("requested member is absent or outside the evidence allowlist")
        raw_name, needed, flags, method, crc, packed, unpacked, local = self.entries[name]
        if unpacked > MAX_MEMBER or packed > MAX_READ or local + LOCAL.size > self.cd_offset:
            raise Rejected("selected member exceeds limits")
        values = LOCAL.unpack(self.source.at(local, LOCAL.size))
        sig, version, local_flags, local_method, _, _, local_crc, local_packed, local_size, names, extra = values
        body_at = local + LOCAL.size + names + extra
        if (sig != b"PK\x03\x04" or (version, local_flags, local_method) != (needed, flags, method) or
                names > 4096 or local_packed == 0xffffffff or local_size == 0xffffffff or
                body_at + packed > self.cd_offset):
            raise Rejected("local ZIP header disagrees with directory")
        header = self.source.at(local + LOCAL.size, names + extra) if names + extra else b""
        if header[:names] != raw_name:
            raise Rejected("local ZIP filename mismatch")
        extras(header[names:])
        if not flags & 8 and (local_crc, local_packed, local_size) != (crc, packed, unpacked):
            raise Rejected("local ZIP sizes/CRC disagree with directory")
        compressed = self.source.at(body_at, packed) if packed else b""
        if method == 0:
            data = compressed
        else:
            try:
                decoder = zlib.decompressobj(-15)
                data = decoder.decompress(compressed, unpacked + 1)
            except zlib.error:
                raise Rejected("invalid deflate member") from None
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise Rejected("incomplete or excessive deflate stream")
        if len(data) != unpacked or zlib.crc32(data) & 0xffffffff != crc:
            raise Rejected("member length/CRC verification failed")
        return data

    def extract(self, destination, names=None):
        names = names or sorted(name for name in self.entries if ALLOWED.fullmatch(name))
        if not names or len(names) != len(set(names)):
            raise Rejected("empty or duplicate member selection")
        for required in ("prepared/manifest.json", "prepared/COMPLETE.json"):
            if required not in self.entries:
                raise Rejected("required prepared marker missing")
        if any(name not in self.entries or not ALLOWED.fullmatch(valid_path(name)) for name in names):
            raise Rejected("member selection outside allowlist")
        if sum(self.entries[name][6] for name in names) > MAX_EXTRACTED:
            raise Rejected("total extracted-byte limit exceeded")
        root = Path(destination).resolve()
        root.mkdir(parents=True, exist_ok=True)
        result = []
        for name in names:
            target = root.joinpath(*PurePosixPath(name).parts)
            if root not in target.resolve().parents:
                raise Rejected("output path escapes destination")
            data = self.member(name)  # Verify all bytes before creating output.
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(data)
            result.append({"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        return {"archive_bytes": self.source.total, "range_body_bytes": self.source.body_bytes,
                "entries_seen": len(self.entries), "members": result}


SOURCE_COMMIT = "203ef7fead92786672ca11c4941c1b09dbd8bfe9"
REPOSITORY_ID = 1195602794
MANIFEST_SHA256 = "3ed82c80f8d3dbe8ab81bb51814d98c05763cdb558dcf376673bd6963e493628"
MODEL_SHA256 = "9ccf13cbe22483463668ab12b2162a85c298a03b7a21f2e3fdf9f6202d110f26"
PRODUCER = {"run": 46972536328, "conclusion": "success", "id": 15657835502,
            "name": "heavy-46972536328", "bytes": 1492984604,
            "sha256": "06cd46c5a77fb933558c4f4039929cd10a88e59152a2aa1e6499e91560e68300"}
CONSUMER = {"run": 46974908702, "conclusion": "failure", "id": 15656803701,
            "name": "heavy-46974908702", "bytes": 411483,
            "sha256": "bb4a58d22f2426acecc8ae9a79733e20aa0f875eeeca7a38647c6c7a097873b1"}
CASE_HASHES = {
    "prepared/cases/jfk/logits.f32": "0463123065a7985a930eb73eff8a515097a26d624b7df4b953298d59e201f01a",
    "prepared/cases/jfk/reference.json": "7331a43b75167535244baf764c8d785dbf421d8531215414ad98ba01e33cc105",
    "prepared/cases/ko369/logits.f32": "126d11c54a18277dbcb8c1a1012cbe7a1bf57071129c0f34f0125847b6dda9c8",
    "prepared/cases/ko369/reference.json": "33f1d134b2c5edfe04636d6739b5d8b5cbbf91ab73a6b08fa477795c863d0f8b",
}
SELECTED = ("prepared/manifest.json", "prepared/COMPLETE.json", *CASE_HASHES)
API_ROOT = "https://api.github.com/repos/CrispStrobe/CrispASR/"


def _request(path, token):
    if not isinstance(token, str) or not token or "\r" in token or "\n" in token:
        raise Rejected("missing or invalid in-memory GitHub credential")
    if not re.fullmatch(r"actions/(?:runs/\d+|artifacts/\d+(?:/zip)?)", path):
        raise Rejected("API path outside fixed owned evidence routes")
    return urllib.request.Request(API_ROOT + path, headers={
        "Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28", "Accept-Encoding": "identity"})


def _body(request, open_fn, cap, exact=None):
    try:
        response = open_fn(request, timeout=30)
    except urllib.error.HTTPError as error:
        code = error.code
        error.close()
        raise Rejected(f"owned evidence request returned HTTP {code}") from None
    except Exception:
        raise Rejected("owned evidence transport failed") from None
    with response:
        if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
            raise Rejected("unexpected evidence response status or encoding")
        length = response.headers.get("Content-Length")
        if length is not None and (not length.isdigit() or int(length) > cap or
                                   (exact is not None and int(length) != exact)):
            raise Rejected("evidence Content-Length outside expected bound")
        if exact is not None and length is None:
            raise Rejected("native archive Content-Length required")
        try:
            data = response.read((exact if exact is not None else cap) + 1)
        except Exception:
            raise Rejected("bounded evidence body read failed") from None
        if len(data) > cap or (exact is not None and len(data) != exact):
            raise Rejected("evidence body size mismatch")
        return data


def _json(request, open_fn):
    try:
        return json.loads(_body(request, open_fn, 1 << 20))
    except (UnicodeError, json.JSONDecodeError):
        raise Rejected("invalid owned evidence JSON") from None


def _verify_metadata(token, expected, open_fn):
    run = _json(_request(f"actions/runs/{expected['run']}", token), open_fn)
    repository = run.get("repository") or {}
    if (run.get("id") != expected["run"] or run.get("status") != "completed" or
            run.get("conclusion") != expected["conclusion"] or run.get("head_sha") != SOURCE_COMMIT or
            repository.get("id") != REPOSITORY_ID or repository.get("full_name") != REPO):
        raise Rejected("run ownership, source or conclusion mismatch")
    artifact = _json(_request(f"actions/artifacts/{expected['id']}", token), open_fn)
    workflow = artifact.get("workflow_run") or {}
    if (artifact.get("id") != expected["id"] or artifact.get("name") != expected["name"] or
            artifact.get("size_in_bytes") != expected["bytes"] or artifact.get("expired") is not False or
            artifact.get("digest") != "sha256:" + expected["sha256"] or
            workflow.get("id") != expected["run"] or workflow.get("head_sha") != SOURCE_COMMIT or
            workflow.get("repository_id") != REPOSITORY_ID or
            workflow.get("head_repository_id") != REPOSITORY_ID):
        raise Rejected("artifact ownership, source, name, size or digest mismatch")


def _archive_url(token, artifact_id, open_fn):
    try:
        response = open_fn(_request(f"actions/artifacts/{artifact_id}/zip", token), timeout=30)
    except urllib.error.HTTPError as error:
        try:
            if error.code != 302:
                raise Rejected(f"owned archive redirect returned HTTP {error.code}")
            location = error.headers.get("Location", "")
        finally:
            error.close()
    except Exception:
        raise Rejected("owned archive redirect transport failed") from None
    else:
        response.close()
        raise Rejected("owned archive endpoint did not redirect")
    parsed = urllib.parse.urlsplit(location)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or
            parsed.password or parsed.fragment or len(location) > 16384):
        raise Rejected("invalid signed evidence URL")
    return location


def _check_native_zip(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_ENTRIES or sum(info.file_size for info in infos) > 8 << 20:
                raise Rejected("native ZIP output exceeds evidence budget")
            names = set()
            for info in infos:
                name = valid_path(info.filename)
                if (name in names or info.flag_bits & 1 or info.compress_type not in (0, 8) or
                        info.file_size > MAX_MEMBER or stat.S_ISLNK(info.external_attr >> 16)):
                    raise Rejected("unsafe native archive member")
                names.add(name)
                if not info.is_dir():
                    with archive.open(info) as member:
                        payload = member.read(info.file_size + 1)
                    if len(payload) != info.file_size or zlib.crc32(payload) & 0xffffffff != info.CRC:
                        raise Rejected("native ZIP size or CRC mismatch")
    except (zipfile.BadZipFile, RuntimeError, EOFError):
        raise Rejected("invalid native evidence archive") from None


def fetch_evidence(token, destination, open_fn=None):
    """Fetch only the frozen evidence inputs; leave model math to the caller.

    Callers obtain token via the existing harness and pass it in memory. The
    default opener refuses redirects: auth remains at the fixed GitHub API.
    The producer's full ZIP SHA is metadata-only; selected members are CRC and
    SHA verified. The small consumer.zip gets a full archive SHA/CRC check.
    """
    opener = open_fn or urllib.request.build_opener(NoRedirect()).open
    _verify_metadata(token, PRODUCER, opener)
    _verify_metadata(token, CONSUMER, opener)
    native_url = _archive_url(token, CONSUMER["id"], opener)
    native = _body(urllib.request.Request(native_url, headers={"Accept-Encoding": "identity"}),
                   opener, CONSUMER["bytes"], exact=CONSUMER["bytes"])
    if hashlib.sha256(native).hexdigest() != CONSUMER["sha256"]:
        raise Rejected("native archive SHA256 mismatch")
    _check_native_zip(native)
    producer_url = _archive_url(token, PRODUCER["id"], opener)
    source = HttpRanges(producer_url, PRODUCER["bytes"], open_fn=opener)
    archive = RangeZip(source)
    if any(name not in archive.entries or archive.entries[name][6] > 1 << 20 for name in SELECTED):
        raise Rejected("selected producer evidence missing or excessive")
    files = {name: archive.member(name) for name in SELECTED}
    if hashlib.sha256(files["prepared/manifest.json"]).hexdigest() != MANIFEST_SHA256:
        raise Rejected("producer manifest SHA256 mismatch")
    try:
        manifest = json.loads(files["prepared/manifest.json"])
        complete = json.loads(files["prepared/COMPLETE.json"])
    except (UnicodeError, json.JSONDecodeError):
        raise Rejected("invalid producer marker JSON") from None
    if (manifest.get("source_commit") != SOURCE_COMMIT or manifest.get("model_sha256") != MODEL_SHA256 or
            {case.get("name") for case in manifest.get("cases", [])} != {"jfk", "ko369"} or
            complete.get("manifest_sha256") != MANIFEST_SHA256 or
            complete.get("model_sha256") != MODEL_SHA256 or complete.get("cases") != 2):
        raise Rejected("producer COMPLETE/manifest source, model or case mismatch")
    for name, digest in CASE_HASHES.items():
        if hashlib.sha256(files[name]).hexdigest() != digest or manifest.get("files", {}).get(name[9:]) != digest:
            raise Rejected("selected producer member SHA256 mismatch")
        if name.endswith("logits.f32") and len(files[name]) != 51866 * 4:
            raise Rejected("selected producer logit vector size mismatch")
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    files["consumer.zip"] = native
    for name, data in files.items():
        target = root.joinpath(*PurePosixPath(name).parts)
        if root not in target.resolve().parents:
            raise Rejected("input path escapes destination")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(data)
    return {"source_commit": SOURCE_COMMIT, "producer_run": PRODUCER["run"],
            "consumer_run": CONSUMER["run"], "consumer_conclusion": "failure",
            "consumer_archive_full_sha_verified": True, "producer_full_archive_sha_verified": False,
            "producer_selected_crc_sha_verified": True, "producer_range_body_bytes": source.body_bytes,
            "manifest_sha256": MANIFEST_SHA256,
            "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                      for name, data in files.items()}}




def main():
    report = {'version': 1, 'source_commit': SOURCE, 'producer_run':46972536328,
              'consumer_run':46974908702, 'model_execution':False, 'native_build':False,
              'scope':'Retained English/Korean logits only; not CUDA model/backend proof',
              'script_sha256':digest(Path(__file__).read_bytes()), 'audit_completed':False,
              'original_gate_passed':False, 'cases':[]}
    try:
        require(Path('/kaggle/input').is_dir(), 'Kaggle-only worker')
        import torch
        require(torch.cuda.is_available(), 'CUDA device unavailable; no retry loop')
        capability = torch.cuda.get_device_capability()
        report['gpu'] = {'name':torch.cuda.get_device_name(), 'capability':list(capability),
                         'torch':torch.__version__, 'cuda_runtime':torch.version.cuda}
        if capability[0]*10+capability[1]<70:
            report['blocker']='P100_UNSUPPORTED by preinstalled torch; no re-push lottery'
            return
        # First real CUDA operation precedes artifact acquisition/model-free audit.
        smoke = torch.tensor([1.,2.,3.], dtype=torch.float64, device='cuda')
        require(torch.dot(smoke,smoke).item()==14., 'CUDA smoke failed')
        repo = Path('/kaggle/working/CrispASR')
        subprocess.run(['git','clone','--depth','1','--branch',
                        'qualify/623-thewhisper-cpu-20261202',
                        'https://github.com/CrispStrobe/CrispASR.git', str(repo)], check=True)
        actual = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        require(actual==SOURCE, 'Harness checkout differs from frozen source')
        sys.path.insert(0,str(repo/'tools/kaggle'))
        import kaggle_harness as kh
        token = kh.kaggle_token_from_dataset('gh_token.txt')
        require(bool(token), 'Attached GitHub credential unavailable')
        report['harness_sha256']=digest((repo/'tools/kaggle/kaggle_harness.py').read_bytes())
        folder = Path('/kaggle/working/evidence')
        report['acquisition'] = fetch_evidence(token, folder)
        del token
        prepared = folder/'prepared'
        manifest_bytes = (prepared/'manifest.json').read_bytes()
        require(digest(manifest_bytes)==MANIFEST_SHA, 'Producer manifest changed')
        manifest = json.loads(manifest_bytes)
        complete = json.loads((prepared/'COMPLETE.json').read_text())
        require(complete['manifest_sha256']==MANIFEST_SHA and complete['cases']==2,
                'Completion marker changed')
        with zipfile.ZipFile(folder/'consumer.zip') as archive:
            native_receipt = json.loads(archive.read('receipt.json'))
            require(native_receipt['source_commit']==SOURCE and native_receipt['passed'] is False,
                    'Retained failed consumer receipt changed')
            require(digest(archive.read('prepared-manifest.json'))==MANIFEST_SHA,
                    'Consumer producer manifest changed')
            for name in ('jfk','ko369'):
                relative = f'cases/{name}/logits.f32'
                raw_ref = (prepared/relative).read_bytes()
                require(digest(raw_ref)==manifest['files'][relative], 'Reference array hash differs')
                raw_native = archive.read(f'{name}/native-logits.f32')
                a,b = floats(raw_ref),floats(raw_native)
                cpu = cpu_metrics(a,b)
                x = torch.tensor(a,dtype=torch.float64,device='cuda')
                y = torch.tensor(b,dtype=torch.float64,device='cuda')
                aa,bb = torch.dot(x,x),torch.dot(y,y)
                gpu = {'cosine':(torch.dot(x,y)/torch.sqrt(aa*bb)).item(),
                       'relative_l2':torch.sqrt(torch.dot(x-y,x-y)/aa).item()}
                require(all(abs(cpu[k]-gpu[k])<1e-10 for k in cpu),
                        'Independent CUDA/CPU metric disagreement')
                original = next(c for c in native_receipt['cases'] if c['name']==name)['logits']
                require(all(abs(cpu[k]-original[k])<1e-10 for k in cpu),
                        'Independent metrics disagree with retained failed run')
                passed = cpu['cosine']>=.999 and cpu['relative_l2']<=.02
                report['cases'].append({'name':name,'reference_sha256':digest(raw_ref),
                     'native_sha256':digest(raw_native),'cpu':cpu,'cuda':gpu,'passed':passed})
        torch.cuda.synchronize()
        report['audit_completed']=True
        report['original_gate_passed']=all(c['passed'] for c in report['cases'])
        report['numerical_cause']='UNKNOWN; aggregate agreement does not establish a source repair'
    except Exception as error:
        report['error']=str(error)
        raise
    finally:
        OUT.parent.mkdir(parents=True,exist_ok=True)
        OUT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    require(report['original_gate_passed'], 'Retained Korean gate remains failed; no promotion')


if __name__ == '__main__':
    main()
