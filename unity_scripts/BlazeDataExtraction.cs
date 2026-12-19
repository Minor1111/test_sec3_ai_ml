using System;
using System.Collections;
using System.Collections.Generic;
//using System.Diagnostics;
using System.IO;
using System.Text;
using Unity.VisualScripting;
using UnityEditor;
using UnityEditor.Experimental.GraphView;
using UnityEditorInternal;
using UnityEngine;
using UnityEngine.TextCore.Text;
//using System.Diagnostics;

public class BlazeDataExtraction : RealTimeAnimation
{
    public bool b_play = false;
    public int StartFrame = 1;
    public BlazePoseDataFile _BlazeMotionData;
    public Actor Character;

    // joint root cubes
    public Transform jointRoot;
    public float cube_scale = 0.02f;
    public float human_size_scale = 5f;
    public float bone_size = 0.12f;

    public GameObject capsulePrefab;     // 기본 캡슐 프리팹
    [SerializeField] 
    public List<GameObject> capsules = new List<GameObject>();
    public float capsuleRadius = 0.15f;


    private List<GameObject> jointCubes = new List<GameObject>();
    public BlazePoseSkeletonBuilder skel_build_bp;

    // 회전 리타게팅용 캐시
    private Dictionary<int, Quaternion> boneRestRotations = new Dictionary<int, Quaternion>();
    private Dictionary<int, Vector3> boneRestDir = new Dictionary<int, Vector3>(); // 본이 바라보는 기본 방향
    private bool restPoseCaptured = false;

    // [추가] 반복 재생 / 재생 속도 (확인·녹화용)
    public bool loopPlay = true;
    public float playbackSpeed = 1f;
    [NonSerialized] public bool clipImported = false;
    private float framePos = 0f;

    // [추가] 손 회전 리타게팅 (손목·검지·새끼 3점으로 손 방향과 손바닥 방향을 맞춤)
    private readonly HumanBodyBones[] handBones = { HumanBodyBones.LeftHand, HumanBodyBones.RightHand };
    private readonly int[] blazeWrist = { 15, 16 };
    private readonly int[] blazePinky = { 17, 18 };
    private readonly int[] blazeIndex = { 19, 20 };
    private Transform[] handT = new Transform[2];
    private Quaternion[] handRestRot = new Quaternion[2];
    private Vector3[] handRestFwd = new Vector3[2];
    private Vector3[] handRestUp = new Vector3[2];
    private bool[] handRestOk = new bool[2];

    // [추가] 손가락 리타게팅 (CSV 가 75개 관절일 때: 33 + 왼손 21 + 오른손 21)
    // MediaPipe Hands 관절 번호: 엄지 1-4, 검지 5-8, 중지 9-12, 약지 13-16, 새끼 17-20 (0 = 손목)
    private static readonly int[,] fingerChain = {
        { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 }, { 13, 14, 15, 16 }, { 17, 18, 19, 20 }
    };
    private static readonly HumanBodyBones[,,] fingerBones = {
        {   // 왼손
            { HumanBodyBones.LeftThumbProximal,  HumanBodyBones.LeftThumbIntermediate,  HumanBodyBones.LeftThumbDistal },
            { HumanBodyBones.LeftIndexProximal,  HumanBodyBones.LeftIndexIntermediate,  HumanBodyBones.LeftIndexDistal },
            { HumanBodyBones.LeftMiddleProximal, HumanBodyBones.LeftMiddleIntermediate, HumanBodyBones.LeftMiddleDistal },
            { HumanBodyBones.LeftRingProximal,   HumanBodyBones.LeftRingIntermediate,   HumanBodyBones.LeftRingDistal },
            { HumanBodyBones.LeftLittleProximal, HumanBodyBones.LeftLittleIntermediate, HumanBodyBones.LeftLittleDistal },
        },
        {   // 오른손
            { HumanBodyBones.RightThumbProximal,  HumanBodyBones.RightThumbIntermediate,  HumanBodyBones.RightThumbDistal },
            { HumanBodyBones.RightIndexProximal,  HumanBodyBones.RightIndexIntermediate,  HumanBodyBones.RightIndexDistal },
            { HumanBodyBones.RightMiddleProximal, HumanBodyBones.RightMiddleIntermediate, HumanBodyBones.RightMiddleDistal },
            { HumanBodyBones.RightRingProximal,   HumanBodyBones.RightRingIntermediate,   HumanBodyBones.RightRingDistal },
            { HumanBodyBones.RightLittleProximal, HumanBodyBones.RightLittleIntermediate, HumanBodyBones.RightLittleDistal },
        },
    };
    private Transform[,,] fingerT = new Transform[2, 5, 3];
    private Quaternion[,,] fingerRestRot = new Quaternion[2, 5, 3];
    private Vector3[,,] fingerRestDir = new Vector3[2, 5, 3];
    private bool[,,] fingerOk = new bool[2, 5, 3];

    // Blaze index별로 "어느 자식을 보고 방향을 잡을지" 정의
    // (부모 Blaze → 자식 Blaze)
    private static readonly Dictionary<int, int> directionChildMap = new Dictionary<int, int>
    {
        {11, 13}, // LeftUpperArm  -> LeftElbow
        {13, 15}, // LeftLowerArm  -> LeftWrist
        {12, 14}, // RightUpperArm -> RightElbow
        {14, 16}, // RightLowerArm -> RightWrist
        {23, 25}, // LeftUpperLeg  -> LeftKnee
        {25, 27}, // LeftLowerLeg  -> LeftAnkle
        {24, 26}, // RightUpperLeg -> RightKnee
        {26, 28}, // RightLowerLeg -> RightAnkle
        {27, 31}, // LeftFoot -> LeftToes
        {28, 32}, // RightFoot -> RightToes
    };

    protected override void Setup()
    {
        _BlazeMotionData = ScriptableObject.CreateInstance<BlazePoseDataFile>();
        b_play = false;
        cube_scale = 0.02f;
    }
    protected override void Close()
    {

    }
    
    //feed functions
    Vector3 ConvertBlazeToUnity(Vector3 bp)
    {
        // y축 반전, z축 방향 전환 (필요 시)
        return new Vector3(-bp.x, bp.y, -bp.z);
    }
    public void UpdateCubes(Transform jointRoot, Vector3[] currentPose)
    {
        if (jointRoot == null)
        {
            Debug.LogWarning(" joint_root is null. Please assign it first.");
            return;
        }

        if (currentPose == null || currentPose.Length == 0)
        {
            Debug.LogWarning("currentPose is empty.");
            return;
        }

        // joint_root 아래의 자식들 중 joint_i 이름을 가진 오브젝트를 찾아 업데이트
        for (int i = 0; i < currentPose.Length; i++)
        {
            Transform joint = jointRoot.Find($"joint_{i}");
            if (joint != null)
            {
                Vector3 position_blaze_to_unity = ConvertBlazeToUnity(currentPose[i])*human_size_scale;
                joint.localPosition = position_blaze_to_unity;
                joint.transform.localScale = new Vector3(capsuleRadius, capsuleRadius, capsuleRadius);
            
            }
            else
            {
                Debug.LogWarning($"⚠️ joint_{i} not found under {jointRoot.name}");
            }
        }
    }
    public Quaternion ComputeRotation(Vector3[] worldJointPos)
    {
        // 1. compute forward
        Vector3 leftShoulder = worldJointPos[11];
        Vector3 rightShoulder = worldJointPos[12];
        Vector3 leftHip = worldJointPos[23];
        Vector3 rightHip = worldJointPos[24];
        // 1.1. right vector
        Vector3 right_axis = rightShoulder - leftShoulder;
        right_axis[1] = 0; // horizontal projection of shoulder vector
        right_axis = right_axis.normalized;
        // 1.2. up vector
        Vector3 shoulder_center = (leftShoulder + rightShoulder)/2;
        Vector3 hip_center      = (leftHip + rightHip)/2;
        Vector3 up = (shoulder_center - hip_center).normalized;
        // 1.3. compute forward & orthogonalized up axis
        Vector3 forward_axis = Vector3.Cross(right_axis,up).normalized;
        Vector3 up_axis = Vector3.Cross(forward_axis,right_axis).normalized;

        // 2. compute rotation
        Matrix4x4 rotMatrix = Matrix4x4.identity;
        rotMatrix.SetColumn(0, new Vector4(right_axis.x, right_axis.y, right_axis.z, 0f));     // X axis
        rotMatrix.SetColumn(1, new Vector4(up_axis.x,    up_axis.y,    up_axis.z,    0f));     // Y axis
        rotMatrix.SetColumn(2, new Vector4(forward_axis.x, forward_axis.y, forward_axis.z, 0f)); // Z axis
        rotMatrix.SetColumn(3, new Vector4(0,0,0,1));
        
        return rotMatrix.rotation;
    }
    Vector3 ToPelvisLocal(Vector3 worldJoint, Quaternion pelvisRot, Vector3 pelvisPos)
    {
        // 1) translation 제거
        Vector3 p = worldJoint - pelvisPos;

        // 2) rotation 역변환 적용
        //   world → local 이므로 inverse 회전 적용
        return Quaternion.Inverse(pelvisRot) * p;
    }

    public void ComputeLocalPositions(Vector3[] worldJointPos, out Matrix4x4 origin, out Vector3[] localJointPos)
    {
        int hipL = 23;
        int hipR = 24;
        // pelvis position
        Vector3 hipPos = (worldJointPos[hipL] + worldJointPos[hipR]) * 0.5f;
        // pelvis rotation
        Quaternion hipRot = ComputeRotation(worldJointPos);
        // pelvis world origin
        Matrix4x4 pelvis = Matrix4x4.identity; 
        pelvis.SetTRS(hipPos,hipRot,pelvis.GetScale());
        origin = pelvis;
        // compute local positions
        Vector3[] _localJntPos = new Vector3[worldJointPos.Length];
        for (int i=0; i <worldJointPos.Length; i++)
        {
            _localJntPos[i] = ToPelvisLocal(worldJointPos[i],hipRot,hipPos);
        }
        localJointPos = _localJntPos;

    }
    public void UpdateBlazePose(BlazePoseSkeletonBuilder skel_bp, Vector3[] currentPose)
    {
        if (currentPose == null || currentPose.Length == 0) return;
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0) return;
        if (Character == null || Character.Bones == null) return;

        // 첫 프레임에 아직 캡처 안 했으면 T-pose 기준 정보 저장
        if (!restPoseCaptured)
        {
            CaptureRestPose(skel_bp);
        }

        // 1) BlazePose 좌표를 Unity 좌표로 모두 변환
        Vector3[] worldJointPos = new Vector3[currentPose.Length];
        for (int i = 0; i < currentPose.Length; i++)
        {
            worldJointPos[i] = ConvertBlazeToUnity(currentPose[i]) * human_size_scale;
        }

        // 2) compute pelvis origin
        Matrix4x4 pelvis = Matrix4x4.identity;
        Vector3[] local_positions = new Vector3[currentPose.Length];
        ComputeLocalPositions(worldJointPos,out pelvis,out local_positions);
        Character.Bones[2].Transform.SetPositionAndRotation(pelvis.GetPosition(),pelvis.rotation);

        // 3) 각 본의 회전을 방향 벡터 기반으로 갱신
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue;

            if (parentBlaze < 0 || parentBlaze >= worldJointPos.Length) continue;
            if (childBlaze < 0 || childBlaze >= worldJointPos.Length) continue;

            if (!boneRestRotations.ContainsKey(parentBone) ||
                !boneRestDir.ContainsKey(parentBone))
                continue;

            // BlazePose 기준 현재 방향 (부모 -> 자식)
            Vector3 targetDir = worldJointPos[childBlaze] - worldJointPos[parentBlaze];
            if (targetDir.sqrMagnitude < 1e-6f) continue;
            targetDir.Normalize();

            // 캐릭터 기본 포즈에서의 방향 / 회전
            Vector3 restDir = boneRestDir[parentBone];
            Quaternion restRot = boneRestRotations[parentBone];

            // 기본 방향 -> 현재 방향으로 회전 델타 계산
            Quaternion delta = Quaternion.FromToRotation(pelvis.rotation * restDir, targetDir);
            
            // 최종 회전 = 델타 * 기본 회전
            Character.Bones[parentBone].Transform.rotation = delta * pelvis.rotation * restRot;
        }

        // [추가] 팔 회전이 끝난 뒤 손 회전, 그다음 손가락
        UpdateHands(worldJointPos, pelvis.rotation);
        UpdateFingers(worldJointPos);
    }


    public void DrawBlazeSkel(BlazePoseSkeletonBuilder skel_bp, float boneSize, Color boneColor)
    {
        // 1. boneMap이 없거나 비어있으면 바로 리턴
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] boneMap is not initialized — skipping draw.");
            return;
        }

        // 2. blazePoseBones도 체크
        if (skel_bp.blazePoseBones == null || skel_bp.blazePoseBones.GetLength(0) == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] blazePoseBones is not defined — skipping draw.");
            return;
        }

        UltiDraw.Begin();

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= Character.Bones.Length) continue;
            if (child < 0 || child >= Character.Bones.Length) continue;
            if (Character.Bones[map_parent] == null || Character.Bones[map_child] == null) continue;

            Vector3 parentPos = Character.Bones[map_parent].Transform.position;
            Vector3 childPos = Character.Bones[map_child].Transform.position;

            float length = Vector3.Distance(parentPos, childPos);

            //UltiDraw.DrawLine(parentPos, childPos,boneSize, boneColor);

            UltiDraw.DrawBone(
                parentPos,
                Quaternion.FromToRotation(Vector3.forward, (childPos - parentPos).normalized),
                12.5f * boneSize * length,
                length,
                Color.grey
            ); // boneColor.Transparent(1f)
        }

        UltiDraw.End();
    }
    
    // Capsule visualization
    public void BuildCapsules(BlazePoseSkeletonBuilder skel_bp)
    {
        // 이전 캡슐 제거
        foreach (var cap in capsules)
            DestroyImmediate(cap);
        capsules.Clear();

        if (capsulePrefab == null)
        {
            capsulePrefab = GameObject.CreatePrimitive(PrimitiveType.Capsule);
            capsulePrefab.name = "CapsulePrefab";
            capsulePrefab.SetActive(true); // 템플릿용
        }

        GameObject capsuleRoot = new GameObject("Capsules");
        // 캡슐 생성
        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            GameObject capsule = Instantiate(capsulePrefab, capsuleRoot.transform);
            capsule.name = $"Capsule_{i}";
            capsule.transform.localScale = new Vector3(capsuleRadius, 0.05f, capsuleRadius);
            capsules.Add(capsule);
        }
    }

    public void EnsureCapsulesExist(BlazePoseSkeletonBuilder skel_bp)
    {
        if (capsules == null)
            capsules = new List<GameObject>();

        // 리스트 길이, null 요소까지 모두 체크해서 이상하면 재빌드
        bool needRebuild = false;

        int expectedCount = skel_bp.blazePoseBones.GetLength(0);

        if (capsules.Count != expectedCount)
        {
            needRebuild = true;
        }
        else
        {
            for (int i = 0; i < capsules.Count; i++)
            {
                if (capsules[i] == null)
                {
                    needRebuild = true;
                    break;
                }
            }
        }

        if (needRebuild)
        {
            Debug.Log("Capsules are missing or invalid — rebuilding.");
            BuildCapsules(skel_build_bp);
        }
        else
        {
            Debug.Log("Using existing capsules from Inspector.");
        }
    }


    public void UpdateCapsules(BlazePoseSkeletonBuilder skel_bp, Actor actor)
    {
        // 안전장치
        if (skel_bp == null || skel_bp.boneMap == null) return;
        if (capsules == null || capsules.Count == 0) return;

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            // boneMap에 인덱스가 없으면 그냥 스킵
            if (!skel_bp.boneMap.ContainsKey(parent) ||
                !skel_bp.boneMap.ContainsKey(child))
            {
                continue;
            }

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= actor.Bones.Length) continue;
            if (child < 0 || child >= actor.Bones.Length) continue;
            if (actor.Bones[map_parent] == null || actor.Bones[map_child] == null) continue;

            // 캡슐 null 체크 방어코드
            if (i >= capsules.Count || capsules[i] == null) continue;

            Vector3 parentPos = actor.Bones[map_parent].Transform.position;
            Vector3 childPos = actor.Bones[map_child].Transform.position;

            bool isHand = false;
            UpdateCapsuleTransform(capsules[i], parentPos, childPos, isHand);
        }
    }


    // ============================
    // ③ 캡슐 위치/회전 업데이트
    // ============================
    private void UpdateCapsuleTransform(GameObject capsule, Vector3 start, Vector3 end, bool isHand)
    {
        Vector3 offset = end - start;
        Vector3 position = start + offset / 2.0f;
        capsule.transform.position = position;
        capsule.transform.rotation = Quaternion.FromToRotation(Vector3.up, offset);

        float length = offset.magnitude;
        capsule.transform.localScale = new Vector3(capsuleRadius, length / 2.0f + 0.03f, capsuleRadius);

        if (isHand && capsule.transform.childCount > 0)
        {
            Transform hand = capsule.transform.GetChild(0);
            if (hand != null)
            {
                hand.localScale = new Vector3(capsuleRadius, 1.0f, capsuleRadius);
                hand.localRotation = Quaternion.FromToRotation(Vector3.up, offset);
                hand.position = end;
            }
        }
    }

    /// <summary>
    /// 캐릭터 T-pose 상태에서
    /// - 각 본의 기본 회전
    /// - 각 본이 바라보는 기본 방향(부모→자식)
    /// 을 한 번만 저장
    /// </summary>
    public void CaptureRestPose(BlazePoseSkeletonBuilder skel_bp)
    {
        boneRestRotations.Clear();
        boneRestDir.Clear();
        restPoseCaptured = false;

        if (Character == null || Character.Bones == null)
        {
            Debug.LogWarning("[BlazeDataExtraction] Character is null, cannot capture rest pose.");
            return;
        }

        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[BlazeDataExtraction] skel_bp / boneMap not ready.");
            return;
        }

        // 1) 각 본의 월드 기준 기본 회전 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int boneIndex = kv.Value;
            if (boneIndex < 0 || boneIndex >= Character.Bones.Length) continue;

            Transform t = Character.Bones[boneIndex].Transform;
            boneRestRotations[boneIndex] = t.rotation;
        }

        // 2) 각 본이 바라보는 방향 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue; // Blaze joint는 방향을 정의X

            if (!skel_bp.boneMap.ContainsKey(childBlaze))
                continue; // 자식 Blaze가 매핑돼 있지 않으면 스킵

            int childBone = skel_bp.boneMap[childBlaze];

            Transform tParent = Character.Bones[parentBone].Transform;
            Transform tChild = Character.Bones[childBone].Transform;

            Vector3 dir = tChild.position - tParent.position;
            if (dir.sqrMagnitude < 1e-6f) continue;
            dir.Normalize();

            boneRestDir[parentBone] = dir;
        }

        CaptureHandRest();

        restPoseCaptured = true;
        Debug.Log("[BlazeDataExtraction] Rest pose captured.");
    }

    // [추가] T-pose 에서 손 본의 기본 회전과 "손이 가리키는 방향 / 손바닥 법선" 을 저장
    void CaptureHandRest()
    {
        Animator anim = Character.GetComponentInChildren<Animator>();
        HumanBodyBones[,] fingers = {
            { HumanBodyBones.LeftMiddleProximal, HumanBodyBones.LeftIndexProximal, HumanBodyBones.LeftLittleProximal },
            { HumanBodyBones.RightMiddleProximal, HumanBodyBones.RightIndexProximal, HumanBodyBones.RightLittleProximal },
        };
        for (int s = 0; s < 2; s++)
        {
            handRestOk[s] = false;
            if (anim == null || !anim.isHuman) continue;

            Transform hand = anim.GetBoneTransform(handBones[s]);
            Transform mid = anim.GetBoneTransform(fingers[s, 0]);
            Transform idx = anim.GetBoneTransform(fingers[s, 1]);
            Transform lit = anim.GetBoneTransform(fingers[s, 2]);
            if (hand == null || idx == null || lit == null)
            {
                Debug.LogWarning($"[BlazeDataExtraction] {handBones[s]}: finger bones not found, hand rotation disabled.");
                continue;
            }

            // 데이터 쪽 계산과 같은 정의: 앞 = 손목→(검지+새끼)/2, 옆 = 새끼→검지
            Vector3 knuckles = mid != null ? mid.position : (idx.position + lit.position) * 0.5f;
            Vector3 fwd = knuckles - hand.position;
            Vector3 side = idx.position - lit.position;
            Vector3 up = Vector3.Cross(fwd, side);
            if (fwd.sqrMagnitude < 1e-8f || up.sqrMagnitude < 1e-8f) continue;

            handT[s] = hand;
            handRestRot[s] = hand.rotation;
            handRestFwd[s] = fwd.normalized;
            handRestUp[s] = up.normalized;
            handRestOk[s] = true;
        }
        Debug.Log($"[BlazeDataExtraction] Hand rest captured: L={handRestOk[0]}, R={handRestOk[1]}");

        // [추가] 손가락 마디별 기본 회전과 기본 방향(이 마디 → 다음 마디)
        int nFingerOk = 0;
        for (int s = 0; s < 2; s++)
            for (int f = 0; f < 5; f++)
                for (int j = 0; j < 3; j++)
                {
                    fingerOk[s, f, j] = false;
                    if (anim == null || !anim.isHuman) continue;
                    Transform t = anim.GetBoneTransform(fingerBones[s, f, j]);
                    if (t == null) continue;

                    Vector3 dir;
                    if (j < 2 && anim.GetBoneTransform(fingerBones[s, f, j + 1]) != null)
                        dir = anim.GetBoneTransform(fingerBones[s, f, j + 1]).position - t.position;
                    else if (t.childCount > 0)
                        dir = t.GetChild(0).position - t.position;            // 끝 마디: 손끝 본
                    else if (j > 0 && fingerOk[s, f, j - 1])
                        dir = fingerRestDir[s, f, j - 1];                      // 손끝 본이 없으면 앞 마디 방향
                    else
                        continue;
                    if (dir.sqrMagnitude < 1e-10f) continue;

                    fingerT[s, f, j] = t;
                    fingerRestRot[s, f, j] = t.rotation;
                    fingerRestDir[s, f, j] = dir.normalized;
                    fingerOk[s, f, j] = true;
                    nFingerOk++;
                }
        Debug.Log($"[BlazeDataExtraction] Finger rest captured: {nFingerOk}/30 bones");
    }

    // [추가] 손가락: 손 회전을 따라간 뒤, 각 마디를 데이터의 마디 방향으로 굽힘
    void UpdateFingers(Vector3[] worldJointPos)
    {
        if (worldJointPos.Length < 75) return;   // 손가락 데이터가 없는 CSV(33개)면 건너뜀
        for (int s = 0; s < 2; s++)
        {
            if (!handRestOk[s] || handT[s] == null) continue;
            int offset = 33 + 21 * s;
            Quaternion handDelta = handT[s].rotation * Quaternion.Inverse(handRestRot[s]);

            for (int f = 0; f < 5; f++)
            {
                Quaternion parentDelta = handDelta;   // 부모(손 또는 앞 마디)가 기본 자세에서 돈 만큼
                for (int j = 0; j < 3; j++)
                {
                    if (!fingerOk[s, f, j]) break;
                    Vector3 a = worldJointPos[offset + fingerChain[f, j]];
                    Vector3 b = worldJointPos[offset + fingerChain[f, j + 1]];
                    Vector3 target = b - a;

                    Quaternion baseRot = parentDelta * fingerRestRot[s, f, j];
                    Quaternion rot = baseRot;   // 데이터가 없으면(길이 0) 손을 따라 기본 모양 유지
                    if (target.sqrMagnitude > 1e-10f)
                    {
                        Vector3 restNow = parentDelta * fingerRestDir[s, f, j];
                        rot = Quaternion.FromToRotation(restNow, target.normalized) * baseRot;
                    }
                    fingerT[s, f, j].rotation = rot;
                    parentDelta = rot * Quaternion.Inverse(fingerRestRot[s, f, j]);
                }
            }
        }
    }

    // [추가] 현재 프레임의 손목·검지·새끼 위치로 손 본 회전을 정함
    void UpdateHands(Vector3[] worldJointPos, Quaternion pelvisRot)
    {
        for (int s = 0; s < 2; s++)
        {
            if (!handRestOk[s] || handT[s] == null) continue;

            Vector3 wrist = worldJointPos[blazeWrist[s]];
            Vector3 pinky = worldJointPos[blazePinky[s]];
            Vector3 index = worldJointPos[blazeIndex[s]];

            Vector3 fwd = (index + pinky) * 0.5f - wrist;
            Vector3 side = index - pinky;
            Vector3 up = Vector3.Cross(fwd, side);
            if (fwd.sqrMagnitude < 1e-8f || up.sqrMagnitude < 1e-8f) continue;

            // 기존 팔 리타게팅과 같은 규칙: 기본 자세는 pelvis 기준이라고 보고 delta 를 곱함
            Quaternion restFrame = Quaternion.LookRotation(pelvisRot * handRestFwd[s], pelvisRot * handRestUp[s]);
            Quaternion targetFrame = Quaternion.LookRotation(fwd.normalized, up.normalized);
            Quaternion delta = targetFrame * Quaternion.Inverse(restFrame);
            handT[s].rotation = delta * pelvisRot * handRestRot[s];
        }
    }


    protected override void Feed()
    {
        // Vector3 vector = _BlazeMotionData.frameDict[0][0];
        // Debug.Log("see " + vector);
        if (b_play)
        {

            // import single data from csvList;
            // [수정] 반복 재생 때 매번 다시 불러오지 않도록 첫 시작에만 import
            if (!clipImported)
            {
                _BlazeMotionData.ImportCSVData(_BlazeMotionData.selectedData, 1.0f);
                EnsureCapsulesExist(skel_build_bp);
                clipImported = true;
                framePos = StartFrame;
            }

            // initialize the data
            if (_BlazeMotionData.frameDict == null || Frame >= _BlazeMotionData.frameDict.Count)
            {
                if (loopPlay && _BlazeMotionData.frameDict != null)
                {
                    // [추가] 끝까지 가면 처음부터 다시
                    framePos = StartFrame;
                    Frame = StartFrame;
                }
                else
                {
                    b_play = false;
                    return;
                }
            }

            Vector3[] currentPose = _BlazeMotionData.frameDict[Frame].ToArray();

            //Debug.Log($" Frame : {Frame} , currentPose {currentPose[0]} / {currentPose.Length}");
            UpdateBlazePose(skel_build_bp, currentPose);

            // [수정] 재생 속도 반영 (0.25 = 4배 느리게)
            framePos += Mathf.Clamp(playbackSpeed, 0.05f, 2f);
            Frame = Mathf.FloorToInt(framePos);
        }

    }
    protected override void Read()
    {
    }
    protected override void Postprocess()
    { }
    protected override void OnGUIDerived()
    { }
    protected override void OnRenderObjectDerived()
    {
        //DrawBlazeSkel(skel_build_bp, bone_size, Color.cyan);
    }

    
    [CustomEditor(typeof(BlazeDataExtraction), true)]
    public class BlazeDataExtraction_Editor : Editor
    {
        public BlazeDataExtraction Target;
        public void Awake()
        {
            Target = (BlazeDataExtraction)target;
            //Target.is_random = true;
            Target.skel_build_bp = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        }
        public override void OnInspectorGUI()
        {
            Inspector();
        }
        private void Inspector()
        {
            Utility.ResetGUIColor();
            Utility.SetGUIColor(UltiDraw.LightGrey);

            // Assigning Target Avatar
            EditorGUILayout.BeginVertical();
            Target.Character = (Actor)EditorGUILayout.ObjectField("Source Actor", Target.Character, typeof(Actor), true);
            EditorGUILayout.EndVertical();

            if (Target._BlazeMotionData != null)
            {
                //BlazeData
                Target._BlazeMotionData.MotionCSVFile_Inspector(Target.Character);
            }

            Target.human_size_scale = EditorGUILayout.FloatField("human_scale", Target.human_size_scale);
            Target.loopPlay = EditorGUILayout.Toggle("loop", Target.loopPlay);
            Target.playbackSpeed = EditorGUILayout.Slider("playback speed", Target.playbackSpeed, 0.1f, 1f);

            EditorGUILayout.Space(10);

            // play button
            if (Utility.GUIButton("reset & play animation", Color.white, Color.red))
            {
                if (Target.Character != null)
                {
                    Animator anim = Target.Character.GetComponentInChildren<Animator>();

                    if (anim != null && anim.isHuman)
                    {
                        // 휴머노이드 캐릭터라면 자동 Humanoid 매핑 사용
                        Target.skel_build_bp.BuildHumanoidMapping(Target.Character, anim);
                    }
                    else
                    {
                        // 아니면 기존 매핑 사용
                        Target.skel_build_bp.BuildMapping(Target.Character);
                    }
                }

                Target.Frame = Target.StartFrame;
                Target.clipImported = false;   // [추가] 고른 CSV 를 새로 불러오게
                Target.b_play = true;
            }

            // [추가] 반복 재생을 멈추는 버튼
            if (Utility.GUIButton("stop", Color.white, Color.black))
            {
                Target.b_play = false;
            }

        }

    }
}
