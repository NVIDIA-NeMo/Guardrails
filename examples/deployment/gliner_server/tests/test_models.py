# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the GLiNER server request model."""

import pytest
from gliner_server.models import MAX_CHUNK_LENGTH, MAX_CHUNKS, GLiNERRequest
from gliner_server.pii_utils import create_text_chunks
from pydantic import ValidationError

CHUNKING_WITH_STEPS = [
    pytest.param(1, 0, id="step-1-no-overlap"),
    pytest.param(384, 383, id="step-1-max-overlap"),
    pytest.param(384, 128, id="default-step"),
]


class TestGLiNERRequestChunking:
    """Tests for the chunking bounds on GLiNERRequest."""

    def test_default_chunking_is_valid(self):
        """The default chunk_length and overlap pass validation."""
        request = GLiNERRequest(text="hello")

        assert (request.chunk_length, request.overlap) == (384, 128)

    @pytest.mark.parametrize("chunk_length", [0, -1])
    def test_rejects_non_positive_chunk_length(self, chunk_length):
        """A chunk_length below 1 is rejected."""
        with pytest.raises(ValidationError, match="chunk_length"):
            GLiNERRequest(text="hello", chunk_length=chunk_length, overlap=0)

    def test_rejects_negative_overlap(self):
        """A negative overlap is rejected."""
        with pytest.raises(ValidationError, match="overlap"):
            GLiNERRequest(text="hello", overlap=-1)

    @pytest.mark.parametrize("overlap", [16, 17])
    def test_rejects_overlap_not_below_chunk_length(self, overlap):
        """An overlap equal to or above chunk_length is rejected."""
        with pytest.raises(ValidationError, match="overlap must be less than chunk_length"):
            GLiNERRequest(text="hello", chunk_length=16, overlap=overlap)

    def test_accepts_max_chunk_length(self):
        """A chunk_length of exactly MAX_CHUNK_LENGTH is accepted."""
        request = GLiNERRequest(text="hello", chunk_length=MAX_CHUNK_LENGTH, overlap=0)

        assert request.chunk_length == MAX_CHUNK_LENGTH

    def test_rejects_chunk_length_above_max(self):
        """A chunk_length above MAX_CHUNK_LENGTH is rejected."""
        with pytest.raises(ValidationError, match="chunk_length"):
            GLiNERRequest(text="hello", chunk_length=MAX_CHUNK_LENGTH + 1, overlap=0)

    @pytest.mark.parametrize(("chunk_length", "overlap"), CHUNKING_WITH_STEPS)
    def test_accepts_text_at_chunk_limit(self, chunk_length, overlap):
        """Text that create_text_chunks splits into exactly MAX_CHUNKS chunks is accepted."""
        text = "A" * (MAX_CHUNKS * (chunk_length - overlap))

        request = GLiNERRequest(text=text, chunk_length=chunk_length, overlap=overlap)

        chunks, _ = create_text_chunks(request.text, request.chunk_length, request.overlap)
        assert len(chunks) == MAX_CHUNKS

    @pytest.mark.parametrize(("chunk_length", "overlap"), CHUNKING_WITH_STEPS)
    def test_rejects_text_above_chunk_limit(self, chunk_length, overlap):
        """Text that would split into more than MAX_CHUNKS chunks is rejected."""
        text = "A" * (MAX_CHUNKS * (chunk_length - overlap) + 1)

        with pytest.raises(ValidationError, match=f"at most {MAX_CHUNKS} are allowed"):
            GLiNERRequest(text=text, chunk_length=chunk_length, overlap=overlap)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
