// Copyright (c) 2023 homuler
//
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file or at
// https://opensource.org/licenses/MIT.

using System.Collections;
using Mediapipe.Tasks.Vision.HandLandmarker;
using UnityEngine;
using UnityEngine.Rendering;

namespace Mediapipe.Unity.Sample.HandLandmarkDetection
{
    public class HandLandmarkerRunner : VisionTaskApiRunner<HandLandmarker>
    {
        [SerializeField] private HandLandmarkerResultAnnotationController _handLandmarkerResultAnnotationController;

        private Experimental.TextureFramePool _textureFramePool;

        public readonly HandLandmarkDetectionConfig config = new HandLandmarkDetectionConfig();

        [Header("손가락 Tip 좌표 출력 설정")]
        [SerializeField] private bool _logFingerTips = true;
        // 손가락 Tip 좌표를 콘솔에 출력할지 여부

        [SerializeField] private int _logFrequency = 10;
        // 몇 프레임마다 한 번 출력할지 설정 (기본값: 10프레임마다)

        private int _frameCounter = 0;
        // 프레임 카운터 (출력 빈도 제어용)

        private float _cachedScreenWidth;
        private float _cachedScreenHeight;
        // 화면 크기 캐싱 (스레드 안전성을 위해 미리 저장)

        [Header("활성화 영역 감지 설정")]
        [SerializeField] private bool _enableActivationZone = true;
        // 활성화 영역 감지 기능 ON/OFF

        [SerializeField] private bool _showActivationZoneVisual = true;
        // 게임 화면에 활성화 영역 시각화

        [SerializeField] [Range(0f, 1f)] private float _activationZoneXMin = 0.3f;
        [SerializeField] [Range(0f, 1f)] private float _activationZoneXMax = 0.7f;
        [SerializeField] [Range(0f, 1f)] private float _activationZoneYMin = 0.3f;
        [SerializeField] [Range(0f, 1f)] private float _activationZoneYMax = 0.7f;
        // 활성화 영역: 화면 중앙 영역 (정규화 좌표 0~1)

        [SerializeField] [Range(-0.5f, 0.5f)] private float _activationZoneZMin = -0.15f;
        [SerializeField] [Range(-0.5f, 0.5f)] private float _activationZoneZMax = 0.05f;
        // Z축 깊이 범위 (검지 MCP 기준)

        private bool _wasActivated = false;
        // 이전 프레임의 활성화 상태 (중복 출력 방지)

        private Vector3 _currentWristPosition = Vector3.zero;
        // 현재 검지 MCP 위치 저장 (시각화용)

        public override void Stop()
        {
            base.Stop();
            _textureFramePool?.Dispose();
            _textureFramePool = null;
        }

        protected override IEnumerator Run()
        {
            Debug.Log($"Delegate = {config.Delegate}");
            Debug.Log($"Image Read Mode = {config.ImageReadMode}");
            Debug.Log($"Running Mode = {config.RunningMode}");
            Debug.Log($"NumHands = {config.NumHands}");
            Debug.Log($"MinHandDetectionConfidence = {config.MinHandDetectionConfidence}");
            Debug.Log($"MinHandPresenceConfidence = {config.MinHandPresenceConfidence}");
            Debug.Log($"MinTrackingConfidence = {config.MinTrackingConfidence}");

            yield return AssetLoader.PrepareAssetAsync(config.ModelPath);

            var options = config.GetHandLandmarkerOptions(config.RunningMode == Tasks.Vision.Core.RunningMode.LIVE_STREAM ? OnHandLandmarkDetectionOutput : null);
            taskApi = HandLandmarker.CreateFromOptions(options, GpuManager.GpuResources);
            var imageSource = ImageSourceProvider.ImageSource;

            yield return imageSource.Play();

            if (!imageSource.isPrepared)
            {
                Debug.LogError("Failed to start ImageSource, exiting...");
                yield break;
            }

            // Use RGBA32 as the input format.
            // TODO: When using GpuBuffer, MediaPipe assumes that the input format is BGRA, so maybe the following code needs to be fixed.
            _textureFramePool = new Experimental.TextureFramePool(imageSource.textureWidth, imageSource.textureHeight, TextureFormat.RGBA32, 10);

            // 화면 크기를 미리 캐싱 (스레드 안전성을 위해)
            _cachedScreenWidth = imageSource.textureWidth;
            _cachedScreenHeight = imageSource.textureHeight;
            Debug.Log($"화면 크기 캐싱 완료: {_cachedScreenWidth} x {_cachedScreenHeight}");

            // NOTE: The screen will be resized later, keeping the aspect ratio.
            screen.Initialize(imageSource);

            SetupAnnotationController(_handLandmarkerResultAnnotationController, imageSource);

            var transformationOptions = imageSource.GetTransformationOptions();
            var flipHorizontally = transformationOptions.flipHorizontally;
            var flipVertically = transformationOptions.flipVertically;
            var imageProcessingOptions = new Tasks.Vision.Core.ImageProcessingOptions(rotationDegrees: (int)transformationOptions.rotationAngle);

            AsyncGPUReadbackRequest req = default;
            var waitUntilReqDone = new WaitUntil(() => req.done);
            var waitForEndOfFrame = new WaitForEndOfFrame();
            var result = HandLandmarkerResult.Alloc(options.numHands);

            // NOTE: we can share the GL context of the render thread with MediaPipe (for now, only on Android)
            var canUseGpuImage = SystemInfo.graphicsDeviceType == GraphicsDeviceType.OpenGLES3 && GpuManager.GpuResources != null;
            using var glContext = canUseGpuImage ? GpuManager.GetGlContext() : null;

            while (true)
            {
                if (isPaused)
                {
                    yield return new WaitWhile(() => isPaused);
                }

                if (!_textureFramePool.TryGetTextureFrame(out var textureFrame))
                {
                    yield return new WaitForEndOfFrame();
                    continue;
                }

                // Build the input Image
                Image image;
                switch (config.ImageReadMode)
                {
                    case ImageReadMode.GPU:
                        if (!canUseGpuImage)
                        {
                            throw new System.Exception("ImageReadMode.GPU is not supported");
                        }
                        textureFrame.ReadTextureOnGPU(imageSource.GetCurrentTexture(), flipHorizontally, flipVertically);
                        image = textureFrame.BuildGPUImage(glContext);
                        // TODO: Currently we wait here for one frame to make sure the texture is fully copied to the TextureFrame before sending it to MediaPipe.
                        // This usually works but is not guaranteed. Find a proper way to do this. See: https://github.com/homuler/MediaPipeUnityPlugin/pull/1311
                        yield return waitForEndOfFrame;
                        break;
                    case ImageReadMode.CPU:
                        yield return waitForEndOfFrame;
                        textureFrame.ReadTextureOnCPU(imageSource.GetCurrentTexture(), flipHorizontally, flipVertically);
                        image = textureFrame.BuildCPUImage();
                        textureFrame.Release();
                        break;
                    case ImageReadMode.CPUAsync:
                    default:
                        req = textureFrame.ReadTextureAsync(imageSource.GetCurrentTexture(), flipHorizontally, flipVertically);
                        yield return waitUntilReqDone;

                        if (req.hasError)
                        {
                            Debug.LogWarning($"Failed to read texture from the image source");
                            continue;
                        }
                        image = textureFrame.BuildCPUImage();
                        textureFrame.Release();
                        break;
                }

                switch (taskApi.runningMode)
                {
                    case Tasks.Vision.Core.RunningMode.IMAGE:
                        if (taskApi.TryDetect(image, imageProcessingOptions, ref result))
                        {
                            _handLandmarkerResultAnnotationController.DrawNow(result);
                        }
                        else
                        {
                            _handLandmarkerResultAnnotationController.DrawNow(default);
                        }
                        break;
                    case Tasks.Vision.Core.RunningMode.VIDEO:
                        if (taskApi.TryDetectForVideo(image, GetCurrentTimestampMillisec(), imageProcessingOptions, ref result))
                        {
                            _handLandmarkerResultAnnotationController.DrawNow(result);
                        }
                        else
                        {
                            _handLandmarkerResultAnnotationController.DrawNow(default);
                        }
                        break;
                    case Tasks.Vision.Core.RunningMode.LIVE_STREAM:
                        taskApi.DetectAsync(image, GetCurrentTimestampMillisec(), imageProcessingOptions);
                        break;
                }
            }
        }

        private void OnHandLandmarkDetectionOutput(HandLandmarkerResult result, Image image, long timestamp)
        {
            _handLandmarkerResultAnnotationController.DrawLater(result);

            // 활성화 영역 감지 기능
            if (_enableActivationZone && result.handLandmarks != null && result.handLandmarks.Count > 0)
            {
                // 첫 번째 손의 검지 MCP(인덱스 5) 위치로 판단
                var indexMcp = result.handLandmarks[0].landmarks[5];
                float indexMcpX = indexMcp.x;
                float indexMcpY = indexMcp.y;
                float indexMcpZ = indexMcp.z;

                // 현재 검지 MCP 위치 저장 (시각화용)
                _currentWristPosition = new Vector3(indexMcpX, indexMcpY, indexMcpZ);

                // 활성화 영역 내에 있는지 확인
                bool isInActivationZone =
                  indexMcpX >= _activationZoneXMin && indexMcpX <= _activationZoneXMax &&
                  indexMcpY >= _activationZoneYMin && indexMcpY <= _activationZoneYMax &&
                  indexMcpZ >= _activationZoneZMin && indexMcpZ <= _activationZoneZMax;

                // 상태 변화가 있을 때만 출력 (중복 방지)
                if (isInActivationZone && !_wasActivated)
                {
                    Debug.Log($"🟢 ACTIVATE - 검지가 활성화 영역에 진입! 위치: ({indexMcpX:F3}, {indexMcpY:F3}, {indexMcpZ:F3})");
                    _wasActivated = true;
                }
                else if (!isInActivationZone && _wasActivated)
                {
                    Debug.Log($"🔴 DEACTIVATE - 검지가 활성화 영역을 벗어남");
                    _wasActivated = false;
                }
            }
            else if (_enableActivationZone && (result.handLandmarks == null || result.handLandmarks.Count == 0))
            {
                // 손이 감지되지 않으면 비활성화
                _currentWristPosition = Vector3.zero;
                if (_wasActivated)
                {
                    Debug.Log($"🔴 DEACTIVATE - 손이 감지되지 않음");
                    _wasActivated = false;
                }
            }

            // 손가락 Tip 좌표 출력 기능 (activate 상태일 때만)
            if (_logFingerTips && result.handLandmarks != null && result.handLandmarks.Count > 0)
            {
                // activate 상태일 때만 출력
                if (_wasActivated)
                {
                    _frameCounter++;

                    // 설정된 빈도마다 한 번만 출력
                    if (_frameCounter >= _logFrequency)
                    {
                        _frameCounter = 0;

                        // 캐싱된 화면 크기 사용 (스레드 안전)
                        float screenWidth = _cachedScreenWidth;
                        float screenHeight = _cachedScreenHeight;

                        // MediaPipe 손 랜드마크 인덱스
                        // 0-20까지 21개의 포인트가 있으며, 손가락 끝(Tip)은:
                        // Thumb_tip: 4, Index_tip: 8, Middle_tip: 12, Ring_tip: 16, Pinky_tip: 20
                        int[] fingerTipIndices = { 4, 8, 12, 16, 20 };
                        string[] fingerNames = { "엄지(Thumb)", "검지(Index)", "중지(Middle)", "약지(Ring)", "새끼(Pinky)" };

                        // 감지된 각 손에 대해 처리
                        for (int handIndex = 0; handIndex < result.handLandmarks.Count; handIndex++)
                        {
                            var landmarks = result.handLandmarks[handIndex];
                            string handedness = result.handedness != null && result.handedness.Count > handIndex
                              ? result.handedness[handIndex].categories[0].categoryName
                              : "Unknown";

                            Debug.Log($"=== 손 #{handIndex} ({handedness}) - 손가락 Tip 좌표 [ACTIVATED] ===");

                            // 각 손가락 끝 좌표 출력
                            for (int i = 0; i < fingerTipIndices.Length; i++)
                            {
                                int tipIndex = fingerTipIndices[i];
                                var landmark = landmarks.landmarks[tipIndex];

                                // 정규화된 좌표 (0~1 범위)
                                float normalizedX = landmark.x;
                                float normalizedY = landmark.y;
                                float normalizedZ = landmark.z;

                                // 화면 픽셀 좌표로 변환
                                // MediaPipe는 Y축이 위에서 아래로 증가하므로 Unity 좌표계에 맞게 변환
                                float screenX = normalizedX * screenWidth;
                                float screenY = (1 - normalizedY) * screenHeight;  // Y축 반전

                                Debug.Log($"  {fingerNames[i]} (인덱스 {tipIndex}): " +
                                         $"정규화 좌표({normalizedX:F3}, {normalizedY:F3}, {normalizedZ:F3}) | " +
                                         $"화면 좌표({screenX:F1}, {screenY:F1})");
                            }

                            Debug.Log("=====================================");
                        }
                    }
                }
                else
                {
                    // activate 상태가 아니면 프레임 카운터 리셋
                    _frameCounter = 0;
                }
            }
        }

        // 게임 화면에 활성화 영역 시각화
        private void OnGUI()
        {
            if (!_showActivationZoneVisual || _cachedScreenWidth == 0 || _cachedScreenHeight == 0)
                return;

            // 활성화 영역을 화면 픽셀 좌표로 변환
            float zoneLeft = _activationZoneXMin * _cachedScreenWidth;
            float zoneRight = _activationZoneXMax * _cachedScreenWidth;
            float zoneTop = _activationZoneYMin * _cachedScreenHeight;
            float zoneBottom = _activationZoneYMax * _cachedScreenHeight;

            float zoneWidth = zoneRight - zoneLeft;
            float zoneHeight = zoneBottom - zoneTop;

            // 활성화 상태에 따라 색상 변경
            UnityEngine.Color zoneColor = _wasActivated ? new UnityEngine.Color(0f, 1f, 0f, 0.3f) : new UnityEngine.Color(1f, 0f, 0f, 0.3f);
            UnityEngine.Color borderColor = _wasActivated ? UnityEngine.Color.green : UnityEngine.Color.red;

            // 반투명 사각형 그리기
            DrawRect(new UnityEngine.Rect(zoneLeft, zoneTop, zoneWidth, zoneHeight), zoneColor);

            // 테두리 그리기 (두께 3픽셀)
            DrawRectOutline(new UnityEngine.Rect(zoneLeft, zoneTop, zoneWidth, zoneHeight), borderColor, 3f);

            // 검지 MCP 위치 표시 (손이 감지된 경우)
            if (_currentWristPosition != Vector3.zero)
            {
                float wristScreenX = _currentWristPosition.x * _cachedScreenWidth;
                float wristScreenY = _currentWristPosition.y * _cachedScreenHeight;

                // 검지 MCP 위치에 원 그리기
                UnityEngine.Color wristColor = _wasActivated ? UnityEngine.Color.green : UnityEngine.Color.yellow;
                DrawCircle(new Vector2(wristScreenX, wristScreenY), 10f, wristColor);

                // 검지 MCP 위치 텍스트 표시
                GUIStyle labelStyle = new GUIStyle(GUI.skin.label);
                labelStyle.fontSize = 14;
                labelStyle.normal.textColor = UnityEngine.Color.white;
                labelStyle.fontStyle = FontStyle.Bold;

                string statusText = _wasActivated ? "ACTIVATED" : "INACTIVE";
                UnityEngine.Color statusColor = _wasActivated ? UnityEngine.Color.green : UnityEngine.Color.red;

                labelStyle.normal.textColor = statusColor;
                GUI.Label(new UnityEngine.Rect(wristScreenX + 15, wristScreenY - 7, 200, 30), statusText, labelStyle);

                // Z축 정보 표시
                labelStyle.fontSize = 12;
                labelStyle.normal.textColor = UnityEngine.Color.white;
                string zInfo = $"Z: {_currentWristPosition.z:F3}";
                bool zInRange = _currentWristPosition.z >= _activationZoneZMin && _currentWristPosition.z <= _activationZoneZMax;
                labelStyle.normal.textColor = zInRange ? UnityEngine.Color.green : UnityEngine.Color.red;
                GUI.Label(new UnityEngine.Rect(wristScreenX + 15, wristScreenY + 10, 200, 30), zInfo, labelStyle);
            }

            // 영역 정보 텍스트 (왼쪽 상단)
            GUIStyle infoStyle = new GUIStyle(GUI.skin.box);
            infoStyle.fontSize = 12;
            infoStyle.normal.textColor = UnityEngine.Color.white;
            infoStyle.alignment = TextAnchor.UpperLeft;

            string info = $"활성화 영역 (Activation Zone)\n" +
                          $"X: {_activationZoneXMin:F2} ~ {_activationZoneXMax:F2}\n" +
                          $"Y: {_activationZoneYMin:F2} ~ {_activationZoneYMax:F2}\n" +
                          $"Z: {_activationZoneZMin:F2} ~ {_activationZoneZMax:F2}";

            GUI.Box(new UnityEngine.Rect(10, 10, 250, 80), info, infoStyle);
        }

        // 사각형 채우기
        private void DrawRect(UnityEngine.Rect rect, UnityEngine.Color color)
        {
            Texture2D texture = new Texture2D(1, 1);
            texture.SetPixel(0, 0, color);
            texture.Apply();
            GUI.DrawTexture(rect, texture);
        }

        // 사각형 테두리 그리기
        private void DrawRectOutline(UnityEngine.Rect rect, UnityEngine.Color color, float thickness)
        {
            // 상단
            DrawRect(new UnityEngine.Rect(rect.x, rect.y, rect.width, thickness), color);
            // 하단
            DrawRect(new UnityEngine.Rect(rect.x, rect.y + rect.height - thickness, rect.width, thickness), color);
            // 왼쪽
            DrawRect(new UnityEngine.Rect(rect.x, rect.y, thickness, rect.height), color);
            // 오른쪽
            DrawRect(new UnityEngine.Rect(rect.x + rect.width - thickness, rect.y, thickness, rect.height), color);
        }

        // 원 그리기
        private void DrawCircle(Vector2 center, float radius, UnityEngine.Color color)
        {
            Texture2D texture = new Texture2D(1, 1);
            texture.SetPixel(0, 0, color);
            texture.Apply();
            GUI.DrawTexture(new UnityEngine.Rect(center.x - radius, center.y - radius, radius * 2, radius * 2), texture);
        }
    }
}