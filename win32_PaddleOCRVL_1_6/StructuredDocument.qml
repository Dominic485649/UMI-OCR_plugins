import QtQuick 2.15
import QtQuick.Controls 2.15
import DocPreviewConnector 1.0

import "../../qt_res/qml/TabPages"
import "../../qt_res/qml/Widgets"
import "../../qt_res/qml/Widgets/ImageViewer"
import "../../qt_res/qml/Configs"
import "../../qt_res/qml/Widgets/Sequence.js" as Sequence

TabPage {
    id: page
    property var inputPaths: []
    property string currentPath: ""
    property int currentPage: 1
    property int pageCount: 0
    property bool previewLoading: false
    property string previewError: ""
    property string documentNameFilter: ""
    property string paddleBackendId: ""
    property var dryRegionOptions: []
    property var documentInfo: ({})
    property var documentResults: ({})
    property var documentStates: ({})
    property var pageFailures: ({})
    property var runPaths: []
    property var finishedPaths: []
    property bool parsing: false
    property bool exporting: false
    property bool cancelRequested: false
    property string activeMissionId: ""
    property var structuredResult: documentResults[currentPath] || ({})
    property var currentResultPage: findResultPage(currentPage)
    property var currentBlocks: currentResultPage ? currentResultPage.blocks || [] : []
    property var resultBlocks: visibleBlocks()
    property string selectedBlockKey: ""
    property bool wholeDocument: false
    property alias mainTab: mainTabs.currentIndex
    property alias resultTab: resultTabs.currentIndex
    property string statusText: ""
    property real pageProgress: 0
    configsComp: configs

    function mergedValues() {
        return Object.assign({}, qmlapp.globalConfigs.getValueDict(), configs.getValueDict())
    }

    function checkSettingsBeforeRun(values) {
        const row = configs.compDict["document.pageRange"]
        if(row && !row.validRange) {
            statusText = qsTr("请填写起止页（正整数或 max），结束页不能早于起始页。")
            qmlapp.popup.simple(statusText, "")
            return false
        }
        if(!paddleBackendId || qmlapp.globalConfigs.documentManager.apiKey !== paddleBackendId) return true
        const prefix = "document." + paddleBackendId + "."
        const path = values[prefix + "pipeline.layoutModelDir"] || values["document.pipeline.layoutModelDir"] || ""
        const result = callPy("checkLayoutModel", path)
        if(result && result.ok) return true
        statusText = result && result.message || qsTr("无法检查版面检测模型。")
        if(result && result.errorType === "LAYOUT_MODEL_MISSING") {
            const hint = qsTr("请选择包含 document_layout 文件夹的模型根目录（上一级），或在设置中下载 PP-DocLayoutV4 ONNX。")
            qmlapp.popup.dialog(qsTr("需要 WinML 版面检测模型"), statusText + "\n\n" + hint, accepted => {
                if(!accepted) return
                const settingsPage = qmlapp.tab.openTabPageByKey("GlobalConfigsPage")
                if(settingsPage) settingsPage.focusGroup(prefix + "pipeline")
            }, "warning", {yesText: qsTr("打开版面检测设置")})
        } else qmlapp.popup.message(qsTr("无法开始文档解析"), statusText, "error")
        return false
    }

    function inputPath(path) {
        const normalized = String(path || "").replace(/\\/g, "/").toLowerCase()
        return inputPaths.find(item => item.replace(/\\/g, "/").toLowerCase() === normalized) || ""
    }

    function pathName(path) { return String(path).replace(/\\/g, "/").split("/").pop() }

    function addPaths(paths, pasted=false) {
        if((parsing && !pasted) || !paths || paths.length === 0) return
        inputPaths = Array.from(new Set(paths.map(path => String(path)).filter(path => path.length)))
        if(!inputPaths.length) return
        documentResults = ({})
        documentStates = ({})
        documentInfo = ({})
        pageFailures = ({})
        if(!pasted) { runPaths = []; finishedPaths = []; pageProgress = 0 }
        selectDocument(inputPaths[0])
        if(!pasted) statusText = qsTr("已选择 %1 个文件。").arg(inputPaths.length)
    }

    function selectDocument(path) {
        if(inputPaths.indexOf(path) < 0) return
        currentPath = path
        const result = documentResults[path] || {}
        const pages = result.data && result.data.pages || []
        currentPage = pages.length ? Number(pages[0].page) : 1
        pageCount = Number((documentInfo[path] || {}).pageCount || 0)
        selectedBlockKey = ""
        resetResultScroll()
        refreshPreview()
    }

    function openFiles() { if(!parsing) openDialog.open() }

    function prepareRun(paths) {
        runPaths = paths.slice()
        finishedPaths = []
        pageProgress = 0
        activeMissionId = ""
        cancelRequested = false
        parsing = true
        mainTab = 1
    }

    function paste() {
        if(parsing) return
        const result = qmlapp.imageManager.pasteDocuments(false)
        if(result.error) { qmlapp.popup.message(qsTr("粘贴失败"), result.error, "error"); return }
        if(result.paths && result.paths.length > 0) { addPaths(result.paths); return }
        if(!result.imgID) { qmlapp.popup.simple(qsTr("剪贴板中没有图片或文档路径"), ""); return }
        const values = mergedValues()
        if(!checkSettingsBeforeRun(values)) return
        prepareRun([])
        const response = callPy("pasteImage", result.imgID, values)
        if(!response || !response.ok || !response.details || !response.details.path) {
            parsing = false
            qmlapp.popup.message(qsTr("粘贴失败"), typeof response === "string" ? response : response && response.message || qsTr("无法准备剪贴板图像"), "error")
            return
        }
        addPaths([response.details.path], true)
        runPaths = inputPaths.slice()
        if(parsing) activeMissionId = response.details.missionId
        statusText = qsTr("正在解析剪贴板图像…")
    }

    function startParse() {
        if(parsing) return
        if(!inputPaths.length) { openFiles(); return }
        const values = mergedValues()
        if(!checkSettingsBeforeRun(values)) return
        const previous = {paths: runPaths, finished: finishedPaths, progress: pageProgress}
        prepareRun(inputPaths)
        statusText = qsTr("正在通过完整文档解析 Pipeline 处理 %1 个文件…").arg(inputPaths.length)
        const response = callPy("parseDocuments", inputPaths, values)
        if(typeof response === "string" && response.length && !response.startsWith("[Error]")) {
            if(parsing) activeMissionId = response
            return
        }
        parsing = false
        runPaths = previous.paths
        finishedPaths = previous.finished
        pageProgress = previous.progress
        statusText = String(response || qsTr("文档解析失败。"))
        qmlapp.popup.message(qsTr("无法开始文档解析"), statusText, "error")
    }

    function cancelParse() {
        if(!parsing || cancelRequested) return
        cancelRequested = true
        const response = callPy("cancel")
        statusText = response && response.message ? response.message : qsTr("已请求取消当前任务。")
        if(response && response.ok === false) cancelRequested = false
    }

    function refreshPreview() {
        if(!currentPath) return
        previewLoading = true
        previewError = ""
        preview.clear()
        previewConnector.preview(currentPath, currentPage, "")
    }

    function setCurrentPage(number) {
        const target = Math.max(1, Math.min(Math.max(1, pageCount), Math.floor(Number(number) || 1)))
        if(currentPage === target) return
        currentPage = target
        selectedBlockKey = ""
        if(!wholeDocument) resetResultScroll()
        refreshPreview()
    }

    function turnPageByWheel(wheel) {
        const delta = wheel.angleDelta.y || wheel.pixelDelta.y
        if(!delta) return false
        setCurrentPage(currentPage + (delta < 0 ? 1 : -1))
        return true
    }

    function findResultPage(number) {
        const pages = structuredResult.data && structuredResult.data.pages || []
        return pages.find(item => Number(item.page) === Number(number)) || null
    }

    function visibleBlocks() {
        if(!wholeDocument) return currentBlocks.map(block => Object.assign({}, block, {page: currentPage}))
        if(structuredResult.data && structuredResult.data.blocks) return structuredResult.data.blocks
        const blocks = []
        for(const item of structuredResult.data && structuredResult.data.pages || [])
            for(const block of item.blocks || []) blocks.push(Object.assign({}, block, {page: Number(item.page)}))
        return blocks
    }

    function blockKey(block) {
        if(!block) return ""
        return `${block.page || currentPage}:${block.globalId !== null && block.globalId !== undefined ? block.globalId : block.id}`
    }

    function selectBlock(block) {
        if(block.page && Number(block.page) !== currentPage) setCurrentPage(block.page)
        selectedBlockKey = blockKey(block)
        for(let index = 0; index < resultBlocks.length; index++) {
            if(blockKey(resultBlocks[index]) === selectedBlockKey) {
                blockList.currentIndex = index
                blockList.positionViewAtIndex(index, ListView.Contain)
                break
            }
        }
    }

    function resultText(index=resultTab) {
        const result = wholeDocument ? structuredResult : currentResultPage
        if(!result) return ""
        if(index === 0 || index === 1) return result.markdown || (result.data || {}).markdown || ""
        return Object.keys(result).length ? JSON.stringify(result, null, 2) : ""
    }

    function resultStatus() {
        if(!currentPath) return qsTr("尚未选择文档")
        const failure = (pageFailures[currentPath] || {})[currentPage]
        if(!wholeDocument && failure) return qsTr("此页解析失败：%1").arg(failure)
        const state = documentStates[currentPath] || ""
        if(!wholeDocument && !currentResultPage)
            return parsing && (state === "pending" || state === "running") ? qsTr("此页尚未返回解析结果，可继续预览原始页面。") : qsTr("此页没有解析结果。")
        if(state === "complete" || state === "empty") return qsTr("解析完成")
        if(parsing) return qsTr("解析中，已完成页可查看；整篇结果尚未最终合并。")
        if(structuredResult.partial) {
            const details = Sequence.warnings(structuredResult.warnings).join("\n")
            const metadata = structuredResult.metadata || {}
            const missing = (metadata.partialBlocks || []).length
            if(missing && !(metadata.failedPages || []).length && !structuredResult.errorType)
                return qsTr("已解析 %1 页，%2 个区域待补。").arg(metadata.pageCount).arg(missing)
                    + (details ? "\n" + details : "")
            return qsTr("任务未完整结束，已保留完成页的结果。") + (details ? "\n" + details : "")
        }
        return qsTr("此页没有解析结果。")
    }

    function resetResultScroll() {
        Qt.callLater(() => {
            textView.resetScroll()
            for(const view of [markdownView, jsonView]) {
                if(view.contentItem) { view.contentItem.contentX = 0; view.contentItem.contentY = 0 }
            }
            blockList.positionViewAtBeginning()
        })
    }
    onWholeDocumentChanged: resetResultScroll()

    function copyResult() {
        const text = resultText()
        if(!text) { qmlapp.popup.simple(qsTr("没有可复制的结果"), ""); return }
        qmlapp.utilsConnector.copyText(text)
        qmlapp.popup.simple(qsTr("已复制结果"), qsTr("共 %1 个字符").arg(text.length))
    }

    function exportAll() {
        if(!structuredResult || ![100, 101].includes(structuredResult.code)) { qmlapp.popup.simple(qsTr("没有可导出的结果"), ""); return }
        if(configs.getValue("output.destination") === "choose") exportDialog.open()
        else saveResult("")
    }

    function saveResult(directory) {
        if(exporting) return
        const formats = ["layered", "text", "md", "json", "jsonl"].filter(key => configs.getValue("output.files." + key))
        const options = {formats: formats, ignoreBlank: configs.getValue("output.ignoreBlank")}
        const partial = (structuredResult.metadata || {}).incomplete ? structuredResult : null
        exporting = !!callPy("startExport", currentPath, directory, options, partial)
    }

    function onExportFinished(path, result) {
        exporting = false
        if(result && result.ok) qmlapp.popup.simple(qsTr("导出完成"), result.details.directory + "\n" + result.message)
        else if(result && result.details && result.details.chooseDirectory && path === currentPath) exportDialog.open()
        else qmlapp.popup.message(qsTr("导出失败"), result && result.message || qsTr("未知错误"), "error")
    }

    function resetPage() {
        if(parsing) return
        previewConnector.clear()
        preview.clear()
        callPy("releaseProjects")
        inputPaths = []
        currentPath = ""
        currentPage = 1
        pageCount = 0
        documentInfo = ({})
        documentResults = ({})
        documentStates = ({})
        pageFailures = ({})
        runPaths = []
        finishedPaths = []
        pageProgress = 0
        activeMissionId = ""
        selectedBlockKey = ""
        previewLoading = false
        previewError = ""
        statusText = qsTr("已清空输入和结果，解析设置保持不变。")
    }

    function closePage() {
        if(parsing) {
            qmlapp.popup.dialog("", qsTr("任务仍在运行。关闭此页会取消当前解析，但不会停止共享模型服务。是否继续？"),
                flag => { if(flag) delPage() }, "warning", {yesText: qsTr("取消任务并关闭")})
            return
        }
        delPage()
    }

    // ========================= 【Python → QML】 =========================

    function acceptMission(missionId) {
        if(!parsing || !missionId || activeMissionId && activeMissionId !== missionId) return false
        if(!activeMissionId) activeMissionId = missionId
        return true
    }
    function onMissionProgress(missionId, stage) {
        if(acceptMission(missionId)) statusText = stage + "…"
    }
    function onMissionStart(missionId) {
        if(!acceptMission(missionId)) return
        // 后端完成启动校验后再清结果；缺模型或摘要错误不影响旧结果。
        const results = Object.assign({}, documentResults)
        const states = Object.assign({}, documentStates)
        const failures = Object.assign({}, pageFailures)
        for(const path of runPaths) { delete results[path]; states[path] = "pending"; delete failures[path] }
        documentResults = results
        documentStates = states
        pageFailures = failures
    }

    function onMissionPartial(missionId, event) {
        if(!acceptMission(missionId) || !event) return
        const path = inputPath(event.path)
        const number = Number(event.page)
        if(!path || !Number.isInteger(number) || number < 1) return
        const states = Object.assign({}, documentStates)
        states[path] = "running"
        documentStates = states
        if(event.failed) {
            const failures = Object.assign({}, pageFailures)
            failures[path] = Object.assign({}, failures[path] || {})
            failures[path][number] = (event.warnings || []).join("\n") || qsTr("文档解析失败。")
            pageFailures = failures
        }
        const result = event.result
        // Python QVariantList 是 QML 序列，不一定满足 Array.isArray。
        const incomingPages = result && (result.code === 100 || result.code === 101) && result.data && result.data.pages
            ? Array.from(result.data.pages).filter(item => item && typeof item === "object" && Number.isInteger(Number(item.page)) && Number(item.page) > 0) : []
        if(incomingPages.length) {
            const previous = documentResults[path] || ({})
            const oldData = previous.data || ({})
            const pages = Array.from(oldData.pages || [])
            for(const item of incomingPages) {
                const index = pages.findIndex(old => Number(old.page) === Number(item.page))
                if(index < 0) pages.push(item)
                else pages[index] = item
            }
            pages.sort((a, b) => Number(a.page) - Number(b.page))
            const results = Object.assign({}, documentResults)
            const assets = Array.from(oldData.assets || [])
            for(const asset of result.data.assets || [])
                if(!assets.some(old => old.path === asset.path && old.id === asset.id)) assets.push(asset)
            const hasContent = pages.some(item => (item.blocks || []).length || item.text || item.markdown)
            results[path] = {code: hasContent ? 100 : 101, partial: true,
                text: pages.map(item => item.text || "").join("\n\n"),
                markdown: pages.map(item => item.markdown || "").join("\n\n"),
                warnings: Array.from(previous.warnings || []).concat(Array.from(event.warnings || [])),
                data: {schemaVersion: 1, pages: pages, assets: assets,
                    blocks: pages.reduce((all, item) => all.concat((item.blocks || []).map(block => Object.assign({}, block, {page: item.page}))), [])},
                metadata: {source: path, pageCount: pages.length, incomplete: true}}
            documentResults = results
        }
        pageProgress = Number(event.totalPages) > 0 ? Math.min(1, Math.max(0, Number(event.completedPages || 0) / Number(event.totalPages))) : 0
    }

    function onMissionGet(missionId, rawPath, result) {
        if(!acceptMission(missionId)) return
        const path = inputPath(rawPath)
        if(!path) return
        if(finishedPaths.indexOf(path) < 0) finishedPaths = finishedPaths.concat([path])
        pageProgress = 0
        const states = Object.assign({}, documentStates)
        if(result && (result.code === 100 || result.code === 101)) {
            const results = Object.assign({}, documentResults)
            results[path] = result
            documentResults = results
            const pages = result.data && result.data.pages || []
            if(path === currentPath && pages.length && !pages.some(item => Number(item.page) === currentPage))
                setCurrentPage(pages[0].page)
            states[path] = result.partial ? "partial" : result.code === 101 ? "empty" : "complete"
            const count = result.metadata && result.metadata.pageCount || (result.data && result.data.pages || []).length
            const blocks = result.metadata && result.metadata.blockCount || 0
            statusText = result.partial ? qsTr("文档部分完成：%1 页，%2 个版面块；详情见结果提示。").arg(count).arg(blocks)
                : result.code === 101 ? qsTr("解析完成，未检测到可提取内容。")
                : qsTr("文档解析完成：%1 页，%2 个版面块。").arg(count).arg(blocks)
        } else {
            states[path] = documentResults[path] ? "partial" : "failed"
            statusText = result && typeof result.data === "string" ? result.data : qsTr("文档解析失败。")
            qmlapp.popup.message(qsTr("文档解析失败"), statusText, "error")
        }
        documentStates = states
    }

    function onMissionEnd(missionId, message) {
        if(!acceptMission(missionId)) return
        parsing = false
        cancelRequested = false
        const states = Object.assign({}, documentStates)
        for(const path of runPaths)
            if(!states[path] || states[path] === "pending" || states[path] === "running") states[path] = documentResults[path] ? "partial" : "failed"
        documentStates = states
        if(message && message.startsWith("[Error]")) {
            statusText = message
            qmlapp.popup.message(qsTr("文档解析异常"), message, "error")
        } else if(message && message.startsWith("[Warning]")) statusText = message
    }

    Component.onCompleted: {
        const state = callPy("initPlugin")
        if(!state || !state.ok) statusText = state && state.message ? state.message : qsTr("文档解析页面初始化失败。")
        else if(state.details) {
            documentNameFilter = state.details.documentNameFilter || ""
            paddleBackendId = state.details.pluginId || ""
            dryRegionOptions = state.details.dryRegionOptions || []
        }
        configs.componentDict = Object.assign({}, configs.componentDict, {pageRange: rangeEditor, dryRegions: dryRegionsEditor})
        configs.reload()
    }

    Configs {
        id: configs
        visible: false
        autoLoad: false
        category_: "StructuredDocument"
        property bool restoringOptions: false
        onConfigurationReloaded: {
            restoringOptions = true
            try {
                const session = page.callPy("sessionOptions") || {}
                for(const key of Object.keys(valueDict)) {
                    const option = originDict[key]
                    // Host 3.2.1 reads old values even for unsaved options and queues first-run defaults.
                    originDict[key] = Object.assign({}, option, {save: false})
                    delete cacheDict[key]
                    if(UmiSettings.contains(category_, key)) UmiSettings.remove(category_, key)
                    setValue(key, key in session ? session[key] : option.default, true)
                }
            } finally {
                restoringOptions = false
            }
        }
        onValueCommitted: (key, value) => {
            if(!restoringOptions) page.callPy("setSessionOption", key, value)
        }
        configDict: ({
            "document": qmlapp.globalConfigs.documentManager.deploy(this, "document"),
            "output": {
                title: qsTr("导出设置"), type: "group",
                destination: {title: qsTr("保存到"), optionsList: [["sourceFolder", qsTr("原文件旁的同名文件夹")], ["choose", qsTr("每次选择目录")]]},
                files: {title: qsTr("保存文件类型"), type: "group", enabledFold: true, fold: false,
                    layered: {title: qsTr("双层可搜索 PDF (.layered.pdf)"), default: false},
                    text: {title: qsTr("文字版 PDF（保留插图）(.text.pdf)"), default: false,
                           toolTip: qsTr("按版面排版正文，保留原位置的插图。图中识别出的文字可搜索和复制。")},
                    md: {title: qsTr("Markdown (.md)"), default: true},
                    json: {title: qsTr("结构化 JSON (.json)"), default: true},
                    jsonl: {title: qsTr("逐页 JSON (.jsonl)"), default: false}
                },
                ignoreBlank: {title: qsTr("忽略空白页"), default: true}
            }
        })
        panelLayout: {
            const groups = defaultPanelLayout()
            const editors = {"document.pageRange": "pageRange", "document.dryRegions": "dryRegions"}
            for(const group of groups) {
                for(const item of group.items || []) {
                    if(editors[item.key]) item.origin = Object.assign({}, item.origin, {type: editors[item.key]})
                }
            }
            return groups
        }
    }

    Component {
        id: rangeEditor
        ConfigItemComp {
            id: rangeRow
            objectName: "documentPageRange"
            actionWidth: editors.width
            readonly property bool validRange: first.acceptableInput && last.acceptableInput &&
                (first.text === "max" || last.text === "max" || Number(first.text) <= Number(last.text))
            updateUI: () => {
                const bounds = String(value()).split(":")
                first.text = bounds[0]
                last.text = bounds[1] || "max"
            }
            function commitBounds() {
                if(first.acceptableInput && last.acceptableInput)
                    value(first.text + ":" + last.text)
            }
            component PageBound: TextField_ {
                width: (parent.width - parent.separatorWidth - 2 * parent.spacing) / 2
                height: parent.height
                focus: false
                selectByMouse: true
                horizontalAlignment: Text.AlignHCenter
                validator: RegularExpressionValidator { regularExpression: /(?:0*[1-9][0-9]*|max)/ }
                onTextEdited: parent.commit()
            }
            Row {
                id: editors
                readonly property real separatorWidth: separator.width
                function commit() { rangeRow.commitBounds() }
                height: rangeRow.height
                anchors.right: parent.right
                anchors.rightMargin: size_.smallSpacing
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(size_.line * 9, parent.width * 0.62)
                spacing: size_.smallSpacing
                PageBound { id: first; objectName: "documentStartPage"; Accessible.name: qsTr("起始页") }
                Text_ { id: separator; height: rangeRow.height; text: qsTr("至"); verticalAlignment: Text.AlignVCenter }
                PageBound { id: last; objectName: "documentEndPage"; Accessible.name: qsTr("结束页") }
            }
        }
    }

    Component {
        id: dryRegionsEditor
        ConfigItemComp {
            id: regionRow
            objectName: "documentDryRegions"
            hasEditor: true
            property var selectedIds: []
            updateUI: () => { selectedIds = String(value() || "").split(",").filter(Boolean) }
            function setChecked(regionId, checked) {
                const ids = selectedIds.filter(id => id !== regionId)
                if(checked) ids.push(regionId)
                value(page.dryRegionOptions.filter(option => ids.includes(option.id)).map(option => option.id).join(","))
            }

            Button {
                id: regionButton
                objectName: "documentDryRegionsButton"
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.right: parent.right
                anchors.margins: 1
                anchors.topMargin: regionRow.editorTopInset + 1
                width: regionRow.editorWidth(0.5)
                enabled: page.dryRegionOptions.length > 0
                text: {
                    const count = regionRow.selectedIds.length
                    const single = count === 1 ? page.dryRegionOptions.find(option => option.id === regionRow.selectedIds[0]) : null
                    return single ? single.title : count ? qsTr("已选 %1 类").arg(count) : qsTr("未选区域")
                }
                Accessible.name: regionRow.title + "：" + text
                onClicked: regionPopup.open()
                background: Rectangle {
                    color: theme.bgColor
                    border.width: 2
                    border.color: regionButton.activeFocus ? theme.specialTextColor : theme.coverColor2
                    radius: size_.btnRadius
                }
                contentItem: Item {
                    Text_ {
                        objectName: "documentDryRegionsSummary"
                        anchors.left: parent.left
                        anchors.right: regionArrow.left
                        anchors.rightMargin: size_.smallSpacing
                        anchors.verticalCenter: parent.verticalCenter
                        text: regionButton.text
                        color: theme.subTextColor
                        elide: Text.ElideRight
                    }
                    Icon_ {
                        id: regionArrow
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        width: size_.smallLine
                        height: width
                        icon: "down"
                        color: theme.subTextColor
                    }
                }
                padding: size_.smallSpacing
            }

            Popup {
                id: regionPopup
                objectName: "documentDryRegionsPopup"
                parent: regionButton
                y: regionButton.height + size_.smallSpacing
                width: regionButton.width
                implicitHeight: Math.min(regionOptions.contentHeight + 2 * padding, size_.line * 12)
                margins: size_.smallSpacing
                padding: size_.smallSpacing
                focus: true
                modal: true
                dim: false
                closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside
                background: Rectangle {
                    color: theme.specialBgColor
                    border.width: 1
                    border.color: theme.coverColor4
                    radius: size_.panelRadius
                }
                enter: Transition {
                    NumberAnimation { property: "opacity"; from: 0; to: 1; duration: 140 }
                    NumberAnimation { property: "scale"; from: 0.98; to: 1; duration: 140; easing.type: Easing.OutCubic }
                }
                exit: Transition {
                    NumberAnimation { property: "opacity"; from: 1; to: 0; duration: 100 }
                }
                onOpened: regionOptions.forceActiveFocus()
                contentItem: ListView {
                    id: regionOptions
                    clip: true
                    model: page.dryRegionOptions
                    ScrollIndicator.vertical: ScrollIndicator { }
                    Keys.onSpacePressed: event => {
                        if(!currentItem) return
                        regionRow.setChecked(currentItem.modelData.id, !currentItem.checked)
                        event.accepted = true
                    }
                    // 整行是一个可切换的按钮，勾选图标不单独处理点击。
                    delegate: ItemDelegate {
                        id: regionChoice
                        required property var modelData
                        objectName: "documentDryRegion_" + modelData.id
                        width: ListView.view.width
                        height: regionRow.lineHeight
                        padding: size_.smallSpacing
                        spacing: size_.smallSpacing
                        text: modelData.title
                        checkable: true
                        checked: regionRow.selectedIds.includes(modelData.id)
                        Accessible.role: Accessible.CheckBox
                        Accessible.checked: checked
                        onToggled: regionRow.setChecked(modelData.id, checked)
                        contentItem: Item {
                            Rectangle {
                                id: regionMark
                                objectName: "documentDryRegionMark"
                                anchors.left: parent.left
                                anchors.verticalCenter: parent.verticalCenter
                                width: Math.round(size_.line * 0.68)
                                height: width
                                color: regionChoice.checked ? theme.specialTextColor : theme.bgColor
                                border.color: regionChoice.checked ? theme.specialTextColor : theme.coverColor4
                                radius: 2
                                Text_ {
                                    anchors.centerIn: parent
                                    visible: regionChoice.checked
                                    text: "✓"
                                    color: theme.bgColor
                                    font.pixelSize: parent.width
                                }
                            }
                            Text_ {
                                objectName: "documentDryRegionLabel"
                                anchors.left: regionMark.right
                                anchors.leftMargin: regionChoice.spacing
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                text: regionChoice.text
                                color: regionChoice.checked ? theme.specialTextColor : theme.subTextColor
                                font.bold: regionChoice.checked
                                elide: Text.ElideRight
                            }
                        }
                        background: Rectangle {
                            color: regionChoice.checked || regionChoice.hovered || regionChoice.activeFocus
                                   || (regionOptions.activeFocus && regionChoice.ListView.isCurrentItem) ? theme.coverColor2 : "transparent"
                            radius: size_.btnRadius
                        }
                    }
                }
            }
        }
    }

    FileDialog_ {
        id: openDialog
        title: qsTr("选择要解析的图片或 PDF")
        selectMultiple: true
        nameFilters: page.documentNameFilter ? [page.documentNameFilter] : []
        onAccepted: page.addPaths(fileUrls_)
    }
    FileDialog_ {
        id: exportDialog
        title: qsTr("选择导出目录")
        selectFolder: true
        onAccepted: { if(fileUrls_.length) page.saveResult(fileUrls_[0]) }
    }

    DocPreviewConnector {
        id: previewConnector
        Component.onDestruction: clear()
        onPreviewInfo: function(info) {
            if(!info || info.path !== page.currentPath || info.page !== page.currentPage) return
            const documents = Object.assign({}, page.documentInfo)
            documents[info.path] = info
            page.documentInfo = documents
            page.pageCount = Number(info.pageCount || 0)
            if(info.error) page.previewError = info.error === "[Warning] is_encrypted" ? qsTr("加密文档暂不支持预览，请先解密。") : info.error
        }
        onPreviewImg: function(imgID) {
            page.previewLoading = false
            if(!imgID || imgID.startsWith("[Error]") || imgID.startsWith("[Warning]")) {
                preview.clear()
                if(imgID && !page.previewError) page.previewError = imgID
                return
            }
            preview.showImgID(imgID)
        }
    }

    component PageNavigator: Row {
        property string namePrefix: ""
        spacing: size_.smallSpacing
        height: size_.line * 1.75
        Button_ {
            objectName: namePrefix + "Previous"
            text_: "‹"
            toolTip: qsTr("上一页")
            width: size_.line * 1.75
            height: parent.height
            enabled: page.currentPage > 1
            onClicked: page.setCurrentPage(page.currentPage - 1)
        }
        TextField_ {
            id: pageNumber
            objectName: namePrefix + "PageNumber"
            width: size_.line * 5.5
            height: parent.height
            focus: false
            enabled: page.pageCount > 0
            property bool wheelFocused: false
            onPressed: mouse => { if(mouse.button === Qt.LeftButton) wheelFocused = true }
            onActiveFocusChanged: { if(!activeFocus) wheelFocused = false }
            horizontalAlignment: Text.AlignHCenter
            inputMethodHints: Qt.ImhDigitsOnly
            Accessible.name: qsTr("页码")
            borderColor: activeFocus ? theme.specialTextColor : theme.coverColor3
            text: String(page.currentPage)
            onEditingFinished: {
                const entry = text.trim()
                if(/^\d+$/.test(entry)) page.setCurrentPage(Number(entry))
                text = Qt.binding(() => String(page.currentPage))
            }
            MouseArea {
                anchors.fill: parent
                acceptedButtons: Qt.NoButton
                onWheel: wheel => {
                    wheel.accepted = pageNumber.activeFocus && pageNumber.wheelFocused
                        && !(wheel.modifiers & Qt.ControlModifier) && page.turnPageByWheel(wheel)
                }
            }
        }
        Text_ { text: "/ " + page.pageCount; height: parent.height; verticalAlignment: Text.AlignVCenter }
        Button_ {
            objectName: namePrefix + "Next"
            text_: "›"
            toolTip: qsTr("下一页")
            width: size_.line * 1.75
            height: parent.height
            enabled: page.currentPage < page.pageCount
            onClicked: page.setCurrentPage(page.currentPage + 1)
        }
    }

    DoubleSwitchableLayout {
        id: doubleLayout
        anchors.fill: parent
        saveKey: "StructuredDocument_1"
        itemA: Panel {
            PageWheel {}
            objectName: "structuredPreviewPanel"
            anchors.fill: parent
            Item {
                id: taskControls
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.margins: size_.spacing
                height: size_.line * 2
                Button_ {
                    id: runButton
                    objectName: "structuredRunCancel"
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: size_.line * 8
                    bold_: true
                    bgColor_: theme.coverColor1
                    bgHoverColor_: theme.coverColor2
                    text_: page.cancelRequested ? qsTr("正在取消…") : page.parsing ? qsTr("取消任务") : qsTr("开始解析")
                    enabled: !page.cancelRequested
                    onClicked: page.parsing ? page.cancelParse() : page.startParse()
                }
                Text_ {
                    objectName: "structuredTaskStatus"
                    anchors.left: parent.left
                    anchors.right: runButton.left
                    anchors.rightMargin: size_.spacing
                    anchors.top: parent.top
                    font.pixelSize: size_.smallText
                    text: page.statusText
                    visible: text.length > 0
                    elide: Text.ElideRight
                }
                HProgressBar {
                    objectName: "structuredTaskProgress"
                    anchors.left: parent.left
                    anchors.right: runButton.left
                    anchors.rightMargin: size_.spacing
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: size_.line * 0.1
                    height: size_.line * 0.5
                    color: theme.bgColor
                    highlightColor: page.parsing ? theme.yesColor : theme.coverColor4
                    percent: page.runPaths.length ? Math.min(1, (page.finishedPaths.length + page.pageProgress) / page.runPaths.length) : 0
                }
            }
            Column {
                id: previewHeader
                anchors.top: taskControls.bottom
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.margins: size_.spacing
                anchors.topMargin: size_.smallSpacing
                spacing: size_.smallSpacing
                Item {
                    width: parent.width
                    height: actions.height + (width < actions.width + previewNavigation.width ? previewNavigation.height : 0)
                    PageNavigator { id: previewNavigation; namePrefix: "preview"; anchors.right: parent.right; anchors.bottom: parent.bottom }
                Row {
                    id: actions
                    readonly property real room: previewHeader.width - previewNavigation.width - spacing * 3
                        - 3 * (size_.line + size_.smallSpacing * 2)
                    readonly property real first: openAction.labelWidth
                    readonly property real second: first + pasteAction.labelWidth
                    readonly property real third: second + clearAction.labelWidth
                    height: size_.line * 1.75
                    spacing: size_.smallSpacing
                    IconTextButton { id: openAction; icon_: "folder"; color: theme.textColor; bgColor_: theme.bgColor; objectName: "structuredOpen"; height: parent.height; toolTip: qsTr("打开"); text_: actions.room < actions.first ? "" : toolTip; enabled: !page.parsing; onClicked: page.openFiles() }
                    IconTextButton { id: pasteAction; icon_: "paste"; color: theme.textColor; bgColor_: theme.bgColor; objectName: "structuredPaste"; height: parent.height; toolTip: qsTr("粘贴"); text_: actions.room < actions.second ? "" : toolTip; enabled: !page.parsing; onClicked: page.paste() }
                    IconTextButton { id: clearAction; icon_: "clear"; color: theme.textColor; bgColor_: theme.bgColor; objectName: "structuredClear"; height: parent.height; toolTip: qsTr("清空"); text_: actions.room < actions.third ? "" : toolTip; enabled: !page.parsing && page.inputPaths.length > 0; onClicked: page.resetPage() }
                }
                }
                ComboBox {
                    objectName: "structuredDocumentSelector"
                    width: parent.width
                    height: visible ? size_.line * 1.75 : 0
                    visible: page.inputPaths.length > 1
                    model: page.inputPaths.map(path => ({label: page.pathName(path), path: path}))
                    textRole: "label"
                    font.pixelSize: size_.text
                    currentIndex: page.inputPaths.indexOf(page.currentPath)
                    onActivated: page.selectDocument(page.inputPaths[currentIndex])
                }
            }
            ImageScale {
                id: preview
                objectName: "structuredPagePreview"
                anchors.top: previewHeader.bottom
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                anchors.margins: size_.spacing
                overlayLayer: Item {
                    width: preview.imageSW
                    height: preview.imageSH
                    visible: !page.previewLoading
                    Repeater {
                        model: page.currentBlocks
                        delegate: Item {
                            id: region
                            objectName: "documentRegion:" + page.blockKey(modelData)
                            property var points: {
                                const source = modelData.polygon && modelData.polygon.length >= 3 ? modelData.polygon : modelData.bbox
                                const result = page.currentResultPage
                                if(!result || !(result.width > 0) || !(result.height > 0)
                                        || !(preview.imageSW > 0) || !(preview.imageSH > 0)) return []
                                const sx = preview.imageSW / result.width, sy = preview.imageSH / result.height
                                return Array.from(source || []).map(point => [Number(point[0]) * sx, Number(point[1]) * sy])
                            }
                            property var bounds: {
                                let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
                                for(const point of points || []) {
                                    minX = Math.min(minX, Number(point[0])); minY = Math.min(minY, Number(point[1]))
                                    maxX = Math.max(maxX, Number(point[0])); maxY = Math.max(maxY, Number(point[1]))
                                }
                                return isFinite(minX) ? [minX, minY, Math.max(1, maxX-minX), Math.max(1, maxY-minY)] : [0, 0, 0, 0]
                            }
                            x: bounds[0]; y: bounds[1]; width: bounds[2]; height: bounds[3]
                            onPointsChanged: regionCanvas.requestPaint()
                            Canvas {
                                id: regionCanvas
                                anchors.fill: parent
                                onPaint: function(paintRegion) {
                                    const ctx = getContext("2d")
                                    ctx.clearRect(0, 0, width, height)
                                    if(!region.points || region.points.length < 3) return
                                    ctx.beginPath()
                                    ctx.moveTo(region.points[0][0] - region.x, region.points[0][1] - region.y)
                                    for(let i = 1; i < region.points.length; ++i) ctx.lineTo(region.points[i][0] - region.x, region.points[i][1] - region.y)
                                    ctx.closePath()
                                    const active = page.selectedBlockKey === page.blockKey(modelData)
                                    ctx.fillStyle = active ? "#3A22A05A" : "#2022A05A"
                                    ctx.strokeStyle = active ? "#22A05A" : "#4A9BFF"
                                    ctx.lineWidth = active ? 3 : 1
                                    ctx.fill(); ctx.stroke()
                                }
                                Connections { target: page; function onSelectedBlockKeyChanged() { regionCanvas.requestPaint() } }
                            }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: page.selectBlock(modelData) }
                        }
                    }
                }
                Text_ {
                    anchors.fill: parent
                    anchors.margins: size_.spacing
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    wrapMode: Text.Wrap
                    visible: !page.currentPath || !!page.previewError || page.previewLoading
                    text: page.previewError || (page.previewLoading ? qsTr("正在读取页面…") : qsTr("拖入图片或 PDF"))
                }
            }
        }
        itemB: Panel {
            PageWheel {}
            objectName: "structuredResultPanel"
            anchors.fill: parent
            TabPanel {
                id: mainTabs
                objectName: "structuredMainTabs"
                anchors.fill: parent
                anchors.margins: size_.spacing
                isMenuTop: doubleLayout.isRow
                menuHeight: size_.line * 2
                tabsModel: [
                    {key: "configs", title: qsTr("设置"), component: configs.panelComponent},
                    {key: "results", title: qsTr("结果"), component: resultArea}
                ]
            }
        }
    }
    Binding { target: configs.panelComponent; property: "enabled"; value: !page.parsing }
    Binding { target: configs.panelComponent.ctrlBar; property: "enabled"; value: !page.parsing }

    Item {
        id: resultArea
        visible: false
        anchors.fill: parent
        property alias ctrlBar: resultControls
        Row {
            id: resultControls
            spacing: size_.smallSpacing
            Button_ { objectName: "structuredCopy"; height: parent.height; text_: qsTr("复制"); onClicked: page.copyResult() }
            Button_ { objectName: "structuredExport"; enabled: !page.exporting; height: parent.height; text_: page.exporting ? qsTr("导出中…") : qsTr("导出"); onClicked: page.exportAll() }
        }
        Item {
            id: resultNavigation
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            height: size_.line * 1.75
            ComboBox {
                id: scopeBox
                objectName: "structuredResultScope"
                anchors.left: parent.left
                width: Math.min(size_.line * 6, Math.max(0, resultPages.x - size_.smallSpacing))
                height: parent.height
                model: [qsTr("当前页"), qsTr("整篇")]
                currentIndex: page.wholeDocument ? 1 : 0
                onActivated: index => page.wholeDocument = index === 1
                Accessible.name: qsTr("结果范围")
                leftPadding: size_.smallSpacing
                rightPadding: downIcon.width + size_.smallSpacing * 2
                contentItem: Text_ {
                    text: scopeBox.currentText
                    verticalAlignment: Text.AlignVCenter
                    color: theme.subTextColor
                    elide: Text.ElideRight
                }
                indicator: Icon_ {
                    id: downIcon
                    anchors.right: parent.right
                    anchors.rightMargin: size_.smallSpacing
                    anchors.verticalCenter: parent.verticalCenter
                    width: size_.smallLine
                    height: width
                    icon: "down"
                    color: theme.subTextColor
                }
                background: Rectangle {
                    color: theme.bgColor
                    border.width: 2
                    border.color: scopeBox.visualFocus ? theme.specialTextColor : theme.coverColor2
                    radius: size_.btnRadius
                    MouseAreaBackgroud { cursorShape: Qt.PointingHandCursor }
                }
                popup: Popup {
                    y: scopeBox.height + size_.smallSpacing
                    width: scopeBox.width
                    padding: size_.smallSpacing
                    implicitHeight: contentItem.implicitHeight + padding * 2
                    contentItem: ListView {
                        clip: true
                        implicitHeight: contentHeight
                        model: scopeBox.popup.visible ? scopeBox.delegateModel : null
                        currentIndex: scopeBox.highlightedIndex
                    }
                    background: Rectangle {
                        color: theme.specialBgColor
                        border.width: 1
                        border.color: theme.coverColor4
                        radius: size_.panelRadius
                    }
                }
                delegate: ItemDelegate {
                    id: scopeOption
                    width: scopeBox.popup.availableWidth
                    height: size_.line + size_.spacing
                    leftPadding: size_.smallSpacing
                    rightPadding: size_.smallSpacing
                    text: modelData
                    highlighted: scopeBox.highlightedIndex === index
                    property bool selected: scopeBox.currentIndex === index
                    contentItem: Text_ {
                        text: scopeOption.text
                        verticalAlignment: Text.AlignVCenter
                        font.bold: scopeOption.selected
                        elide: Text.ElideRight
                        color: scopeOption.selected ? theme.specialTextColor : theme.subTextColor
                    }
                    background: Rectangle {
                        color: scopeOption.selected || scopeOption.highlighted || scopeOption.hovered ? theme.coverColor2 : "transparent"
                        radius: size_.btnRadius
                        Rectangle {
                            visible: scopeOption.selected
                            anchors.left: parent.left
                            anchors.verticalCenter: parent.verticalCenter
                            width: 3
                            height: parent.height * 0.55
                            radius: width / 2
                            color: theme.specialTextColor
                        }
                    }
                }
            }
            PageNavigator { id: resultPages; namePrefix: "result"; anchors.right: parent.right }
        }
        Text_ {
            id: resultState
            objectName: "structuredResultStatus"
            anchors.top: resultNavigation.bottom
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.topMargin: size_.smallSpacing
            color: theme.subTextColor
            font.pixelSize: size_.smallText
            wrapMode: Text.Wrap
            text: page.resultStatus()
        }
        TabPanel {
            id: resultTabs
            objectName: "structuredResultTabs"
            Component.onCompleted: if("animatePages" in resultTabs) resultTabs.animatePages = false
            anchors.top: resultState.bottom
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            anchors.topMargin: size_.smallSpacing
            menuHeight: size_.line * 1.75
            tabsModel: [
                {key: "preview", title: qsTr("预览"), component: textView},
                {key: "markdown", title: qsTr("Markdown 源码"), component: markdownView},
                {key: "json", title: qsTr("JSON"), component: jsonView},
                {key: "blocks", title: qsTr("结构块"), component: blockList}
            ]
        }
        DocumentMarkdownPreview {
            id: textView
            objectName: "structuredRenderedPreview"
            anchors.fill: parent
            visible: false
            text: page.resultText(0)
            // Internal preview hints. Older hosts can still use text/resources.
            readonly property var pageSpans: {
                if(!page.wholeDocument) return []
                const pages = (page.structuredResult.data || {}).pages || []
                let cursor = 0, spans = []
                for(const item of pages) {
                    if(!item.markdown) continue
                    const start = text.indexOf(item.markdown, cursor)
                    if(start < 0) return []
                    cursor = start + item.markdown.length
                    spans.push([item.page, start, cursor])
                }
                return spans
            }
            resources: page.wholeDocument ? ((page.structuredResult.data || {}).assets || [])
                : ((page.currentResultPage || {}).resources || [])
        }
        ScrollView {
            id: markdownView
            objectName: "structuredMarkdownScroll"
            anchors.fill: parent
            visible: false
            clip: true
            contentWidth: availableWidth
            TextArea {
                objectName: "structuredMarkdownContent"
                width: markdownView.availableWidth
                readOnly: true
                selectByMouse: true
                selectByKeyboard: true
                textFormat: TextEdit.PlainText
                wrapMode: TextEdit.Wrap
                font.family: theme.dataFontFamily
                font.pixelSize: size_.text
                color: theme.textColor
                background: null
                text: page.resultTab === 1 ? page.resultText(1) : ""
            }
        }
        ScrollView {
            id: jsonView
            objectName: "structuredJsonScroll"
            anchors.fill: parent
            visible: false
            clip: true
            contentWidth: Math.max(availableWidth, jsonText.implicitWidth)
            TextArea {
                id: jsonText
                objectName: "structuredJsonContent"
                width: Math.max(jsonView.availableWidth, implicitWidth)
                readOnly: true
                selectByMouse: true
                selectByKeyboard: true
                textFormat: TextEdit.PlainText
                wrapMode: TextEdit.NoWrap
                font.family: theme.dataFontFamily
                font.pixelSize: size_.text
                color: theme.textColor
                background: null
                text: page.resultTab === 2 ? page.resultText(2) : ""
            }
        }
        ListView {
            id: blockList
            objectName: "structuredBlocks"
            anchors.fill: parent
            visible: false
            model: page.resultTab === 3 ? page.resultBlocks : []
            clip: true
            delegate: Rectangle {
                width: blockList.width
                height: Math.max(size_.line * 1.7, blockText.implicitHeight + size_.smallSpacing * 2)
                color: page.selectedBlockKey === page.blockKey(modelData) ? theme.coverColor2 : "transparent"
                border.width: 1
                border.color: theme.coverColor3
                radius: size_.btnRadius
                Text_ {
                    id: blockText
                    anchors.fill: parent
                    anchors.margins: size_.smallSpacing
                    wrapMode: Text.Wrap
                    text: (page.wholeDocument ? qsTr("第 %1 页").arg(modelData.page) + " · " : "")
                        + `[${modelData.order === null || modelData.order === undefined ? "-" : modelData.order}] ${modelData.categoryName || modelData.category}: ${modelData.content || ""}`
                }
                MouseArea { anchors.fill: parent; onClicked: page.selectBlock(modelData) }
            }
            ScrollBar.vertical: ScrollBar { }
        }
    }
    DropArea_ { anchors.fill: parent; enabled: !page.parsing; callback: page.addPaths }
    component PageWheel: MouseArea {
        anchors.fill: parent
        z: 4
        acceptedButtons: Qt.NoButton
        onWheel: wheel => {
            // Ctrl 滚轮先于图像/网页缩放；到页界也消费事件。
            wheel.accepted = !!(wheel.modifiers & Qt.ControlModifier)
            if(wheel.accepted) page.turnPageByWheel(wheel)
        }
    }
}
